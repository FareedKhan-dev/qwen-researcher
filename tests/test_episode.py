"""tests/test_episode.py: the eval loop replays the teacher's own turns and rebuilds the training sequence.

A scripted generator returns each released assistant turn as the tokens a model would generate (a call
turn ends on `</tool_call>`, the answer turn stops on `<|im_end|>`, left for the loop to append), and a
scripted browser returns each recorded tool result. The token sequence the loop builds must equal the
training sequence of the same trajectory, so training and evaluation share one token path.
"""

import pytest

from qrkit import agent, convert, released, template


def _rows(n: int = 3) -> list[dict]:
    out = []
    for row in released.iter_rows((42,)):
        try:
            msgs = convert.harmony_to_qwen(row)
        except convert.ConversionError:
            continue
        if 2 <= len(convert.calls_of(msgs)) <= 6:
            out.append(msgs)
        if len(out) == n:
            break
    return out


class _ScriptedBrowser:
    def __init__(self, results):
        self.results = list(results)

    def call(self, name, args):
        return self.results.pop(0)


@pytest.mark.parametrize("msgs", _rows())
def test_replayed_teacher_turns_rebuild_the_training_sequence(msgs):
    turns = [m for m in msgs if m["role"] == "assistant"]
    results = [m["content"] for m in msgs if m["role"] == "tool"]
    tok = template.tokenizer()

    def generate(prompt_ids, max_new):
        m = turns.pop(0)
        ids = tok.encode(template.generation_text(m), add_special_tokens=False)
        if m.get("tool_calls"):
            assert ids[-1] == template.TOOL_CALL_END
            return ids, template.TOOL_CALL_END, "stop"
        return ids, template.IM_END, "stop"  # the stop id is not in the ids; the loop appends it

    out = agent.run_episode(msgs[:2], generate, _ScriptedBrowser(results))
    built = template.build_sequence(msgs)
    assert out["end"] == "answered"
    assert out["answer"] == msgs[-1]["content"].strip()
    assert out["calls"] == {k: v for k, v in _count_calls(msgs).items()}
    # identical through the final <|im_end|>; training adds the template's closing newline, unsupervised
    assert out["ids"] == built["ids"][:-1]
    assert built["ids"][-1] == 198 and built["mask"][-1] == 0 and built["mask"][-2] == 1


def _count_calls(msgs):
    counts = {}
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            name = tc["function"]["name"].split(".")[-1]
            counts[name] = counts.get(name, 0) + 1
    return counts


def test_stop_episode_ends_with_its_reason():
    def generate(prompt_ids, max_new):
        raise agent.StopEpisode("deadline")

    msgs = [{"role": "system", "content": convert.system_prompt()}, {"role": "user", "content": "Question: x"}]
    out = agent.run_episode(msgs, generate, _ScriptedBrowser([]))
    assert out["end"] == "deadline" and out["turns"] == [] and out["answer"] == ""


def test_a_turn_that_uses_up_the_tokens_gets_no_second_try():
    asked = []

    def generate(prompt_ids, max_new):
        asked.append(max_new)
        assert max_new > 0, "the server refuses a request for zero tokens"
        return template.encode("thinking without an end ") * 40, None, "length"  # an empty turn, cut by its limit

    one_try = len(template.encode("thinking without an end ")) * 40
    out = agent.run_episode(_rows(1)[0][:2], generate, _ScriptedBrowser([]), max_generated=one_try)
    assert out["end"] == "token cap" and len(asked) == 1 and out["answer"] == ""


def test_the_recorded_server_error_at_the_token_limit_reads_as_the_token_cap():
    from qrkit import config
    full = config.MAX_GENERATED_PER_QUESTION
    assert agent.settled_end({"end": "server error: HTTPStatusError", "generated_tokens": full}) == "token cap"
    assert agent.settled_end({"end": "server error: HTTPStatusError", "generated_tokens": full - 1}) == "server error"
    assert agent.settled_end({"end": "crash: ValueError: x", "generated_tokens": 5}) == "crash"
    assert agent.settled_end({"end": "answered", "generated_tokens": full}) == "answered"
    cut = lambda n, finish="length": {"end": "empty turns", "generated_tokens": 900, "turns": [{"finish": finish, "tokens": n}]}  # noqa: E731
    assert agent.settled_end(cut(config.MAX_NEW_TOKENS_PER_TURN)) == "endless turn"
    assert agent.settled_end(cut(246)) == "context cap"
    assert agent.settled_end(cut(3, "stop")) == "empty turns"
    assert agent.settled_end(cut(246) | {"generated_tokens": full}) == "token cap"


def test_stale_searches_counts_runs_that_bring_nothing_new():
    a, b, c = {"1", "2"}, {"2", "3"}, {"1", "3"}
    assert agent.stale_searches([a, b, c, a]) == {"searches": 4, "stale": 2, "longest": 2, "start": 3, "stuck": False}  # c adds nothing to a and b
    assert agent.stale_searches([a, a, b, b]) == {"searches": 4, "stale": 2, "longest": 1, "start": 2, "stuck": False}
    assert agent.stale_searches([a] + [a] * agent.STUCK_AFTER)["stuck"]
    assert not agent.stale_searches([a] + [a] * (agent.STUCK_AFTER - 1))["stuck"]
    assert agent.stale_searches([]) == {"searches": 0, "stale": 0, "longest": 0, "start": 0, "stuck": False}


def test_pages_and_links_are_read_back_from_the_tokens():
    """The pages of a conversation come back in order, and only the links on the screen count."""
    page = "[0] a query (web-search://ts=1)\n**viewing lines [0 - 5] of 9**\n\nL4: * 【0†First†a.org】 text\nL5: * 【2†Third†c.org】 text"
    text = ("<|im_start|>user\nQuestion: q<|im_end|>\n<|im_start|>assistant\n<think>\nx\n</think>\n\n<|im_end|>\n"
            f"<|im_start|>user\n<tool_response>\n{page}\n</tool_response><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nsecond\n</tool_response><|im_end|>\n")
    assert agent.pages_shown(template.encode(text)) == [page, "second"]
    assert agent.on_screen(page, ["d0", "d1", "d2"]) == {0: "d0", 2: "d2"}
    assert agent.on_screen(page, ["d0"]) == {0: "d0"}

