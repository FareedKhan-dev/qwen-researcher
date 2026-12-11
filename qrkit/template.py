"""qrkit/template.py: one segment builder for training sequences and for the evaluation loop's prompts.

Qwen3.5's chat template writes every assistant turn after the question as
`<|im_start|>assistant\\n<think>\\n` + reasoning + `\\n</think>\\n\\n` + content + calls + `<|im_end|>\\n`,
and wraps each tool result as a user turn. At inference the model writes the middle part itself, from
after `<think>\\n` to its stop token, and we append the rest. Training sequences are built from exactly
those segments, tokenized at exactly those boundaries, so the student is trained on the token splits it
will see at test time. With empty reasoning the full render and the segments differ by design: the render
writes `<think>\\n\\n</think>` (one token for the two newlines) where inference writes `<think>\\n` and then
generates `\\n</think>`.
"""

from __future__ import annotations

import functools
import json

from . import config

TOKENIZER_DIR = config.RAW / "qwen35_4b_tok"
IM_START, IM_END, ENDOFTEXT = 248045, 248046, 248044
THINK, THINK_END = 248068, 248069
TOOL_CALL, TOOL_CALL_END = 248058, 248059
STOP_IDS = (IM_END, ENDOFTEXT, TOOL_CALL_END)  # the repo has no generation_config.json, so these are explicit


@functools.lru_cache(maxsize=1)
def tokenizer():
    """The student's tokenizer, loaded once, with its special ids checked."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    expected = {"<|im_start|>": IM_START, "<|im_end|>": IM_END, "<|endoftext|>": ENDOFTEXT,
                "<think>": THINK, "</think>": THINK_END, "<tool_call>": TOOL_CALL, "</tool_call>": TOOL_CALL_END}
    for text, idx in expected.items():
        got = tok.convert_tokens_to_ids(text)
        assert got == idx, f"{text} has id {got}, expected {idx}"
    return tok


def encode(text: str) -> list[int]:
    return tokenizer().encode(text, add_special_tokens=False)


def render(messages: list[dict], *, generation_prompt: bool = False) -> str:
    """The template's own render of a conversation, with the three browser tools."""
    return tokenizer().apply_chat_template(messages, tools=config.TOOLS, tokenize=False,
                                           add_generation_prompt=generation_prompt)


def arg_text(value) -> str:
    """A parameter value as the template writes it: JSON for objects and lists, `|string` otherwise."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def call_text(name: str, arguments: dict) -> str:
    """One call in Qwen3.5's XML form."""
    params = "".join(f"<parameter={k}>\n{arg_text(v)}\n</parameter>\n" for k, v in arguments.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def generation_text(message: dict) -> str:
    """What the model writes in one assistant turn: from after `<think>\\n` up to its stop token."""
    reasoning = (message.get("reasoning_content") or "").strip()
    content = (message.get("content") or "").strip()
    text = f"{reasoning}\n</think>\n\n{content}"
    for j, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function", tc)
        lead = ("\n\n" if content else "") if j == 0 else "\n"
        text += lead + call_text(fn["name"], fn["arguments"])
    return text


def between_text(result: str) -> str:
    """What we append after a call: the turn's end, the result as a user turn, and the next turn's start."""
    return (f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{(result or '').strip()}\n</tool_response>"
            f"<|im_end|>\n<|im_start|>assistant\n<think>\n")


def prefix_text(messages: list[dict]) -> str:
    """System and question, ending with the first `<|im_start|>assistant\\n<think>\\n`."""
    return render(messages[:2], generation_prompt=True)


def build_sequence(messages: list[dict]) -> dict:
    """Token ids and loss mask of one converted conversation, segment by segment.

    Supervised: every generation segment, and the final `<|im_end|>`. Not supervised: the prompt, the
    tool results, the template's own framing. Returns ids, mask, the joined text and counts.
    """
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    prefix = prefix_text(messages)
    ids, mask, text = encode(prefix), [], prefix
    mask = [0] * len(ids)
    rest = messages[2:]
    k = 0
    while k < len(rest):
        m = rest[k]
        assert m["role"] == "assistant", f"expected an assistant turn, got {m['role']}"
        gen = generation_text(m)
        g = encode(gen)
        ids += g
        mask += [1] * len(g)
        text += gen
        if m.get("tool_calls"):
            result = rest[k + 1]
            assert result["role"] == "tool", "a call must be followed by its result"
            b = between_text(result["content"])
            bi = encode(b)
            ids += bi
            mask += [0] * len(bi)
            text += b
            k += 2
        else:
            ids += [IM_END] + encode("\n")
            mask += [1, 0]
            text += "<|im_end|>\n"
            k += 1
    return {"ids": ids, "mask": mask, "text": text, "tokens": len(ids), "supervised": sum(mask)}


def check_against_render(messages: list[dict], built: dict) -> dict:
    """The segment build against the template's full render: equal text always, equal tokens when every
    turn has reasoning (the documented exception is empty reasoning)."""
    full = render(messages)
    every_turn_thinks = all((m.get("reasoning_content") or "").strip() for m in messages if m["role"] == "assistant")
    same_text = built["text"] == full
    same_ids = (built["ids"] == encode(full)) if every_turn_thinks else None
    return {"same_text": same_text, "same_ids": same_ids, "every_turn_thinks": every_turn_thinks}


class TokenPrompt:
    """The evaluation loop's prompt: it only ever grows, so the server's prefix cache always hits."""

    def __init__(self, messages: list[dict]):
        self.ids = encode(prefix_text(messages))
        self.turns = 0

    def add_generation(self, generated_ids: list[int], stop_id: int | None) -> None:
        """Append the model's own tokens, plus the stop token if the server left it out."""
        self.ids += list(generated_ids)
        if stop_id is not None and (not generated_ids or generated_ids[-1] != stop_id):
            self.ids.append(stop_id)
        self.turns += 1

    def add_result(self, result: str) -> None:
        self.ids += encode(between_text(result))
