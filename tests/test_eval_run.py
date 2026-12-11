"""tests/test_eval_run.py: the eval loop's requests and its reading of vLLM's replies (mock server)."""

import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vm"))
import eval_run  # noqa: E402

from qrkit import agent, config, template  # noqa: E402


def _client(reply, seen):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json=reply(body))
    return httpx.Client(transport=httpx.MockTransport(handler))


def _usage():
    return {"prompt": 0, "cached": 0, "lock": threading.Lock()}


def test_request_carries_token_ids_stop_ids_sampling_and_a_stable_seed():
    seen, usage = [], _usage()
    reply = lambda b: {"choices": [{"token_ids": [1, 2, template.TOOL_CALL_END], "finish_reason": "stop",  # noqa: E731
                                    "stop_reason": template.TOOL_CALL_END}],
                       "usage": {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}}}
    gen = eval_run.make_generate(_client(reply, seen), "http://x", "base", "q1", time.time() + 60, usage)
    ids, stop, finish = gen([5, 6, 7], 100)
    assert (ids, stop, finish) == ([1, 2, template.TOOL_CALL_END], template.TOOL_CALL_END, "stop")
    b = seen[0]
    assert b["prompt"] == [5, 6, 7] and b["max_tokens"] == 100 and b["return_token_ids"] is True
    assert b["stop_token_ids"] == list(template.STOP_IDS) and b["skip_special_tokens"] is False
    assert all(b[k] == v for k, v in config.SAMPLING.items())
    gen2 = eval_run.make_generate(_client(reply, seen), "http://x", "base", "q1", time.time() + 60, _usage())
    gen2([5], 10)
    assert seen[1]["seed"] == b["seed"]  # same question, same turn, same seed
    assert usage["prompt"] == 3 and usage["cached"] == 2


def test_a_missing_closing_tag_is_appended_and_a_length_cut_is_reported():
    seen = []
    reply = lambda b: {"choices": [{"token_ids": [1, 2], "finish_reason": "stop",  # noqa: E731
                                    "stop_reason": template.TOOL_CALL_END}]}
    gen = eval_run.make_generate(_client(reply, seen), "http://x", "base", "q", time.time() + 60, _usage())
    assert gen([5], 10) == ([1, 2, template.TOOL_CALL_END], template.TOOL_CALL_END, "stop")
    reply2 = lambda b: {"choices": [{"token_ids": [1, 2], "finish_reason": "length", "stop_reason": None}]}  # noqa: E731
    gen2 = eval_run.make_generate(_client(reply2, seen), "http://x", "base", "q", time.time() + 60, _usage())
    assert gen2([5], 2) == ([1, 2], None, "length")


def test_a_closed_box_stops_the_episode():
    gen = eval_run.make_generate(_client(lambda b: {}, []), "http://x", "base", "q", time.time() - 1, _usage())
    with pytest.raises(agent.StopEpisode):
        gen([5], 10)
