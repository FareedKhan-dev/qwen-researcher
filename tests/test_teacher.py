"""tests/test_teacher.py: the chat teacher's loop with a scripted API and a scripted browser."""

from types import SimpleNamespace

from qrkit import config, convert, teacher, template


class FakeClient:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, model, messages, **kw):
        self.seen.append(([dict(m) for m in messages], kw))
        return self.replies.pop(0)


class FakeBrowser:
    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        return f"[{len(self.calls) - 1}] a page"


def reply(text="", reasoning="", calls=(), ok=True, error=""):
    return SimpleNamespace(ok=ok, text=text, reasoning=reasoning, error=error, usage={"completion_tokens": 7, "prompt_tokens": 50},
                           latency_s=1.0, tool_calls=[{"id": f"c{i}", "name": n, "arguments": a, "raw": "{}"} for i, (n, a) in enumerate(calls)])


def test_names_go_to_the_api_without_dots_and_come_back():
    names = [t["function"]["name"] for t in teacher.api_tools()]
    assert names and all("." not in n for n in names)
    assert [teacher.FROM_API[n] for n in names] == [t["function"]["name"] for t in config.TOOLS]


def test_an_episode_keeps_the_students_format():
    client, browser = FakeClient([
        reply(reasoning="look it up", calls=[("browser_search", {"query": "kami"}), ("browser_open", {"id": 1})]),
        reply(reasoning="open it", calls=[("browser_open", {"cursor": 0, "id": 2})]),
        reply(text="Exact Answer: kami", reasoning="found")]), FakeBrowser()
    out = teacher.run_chat_episode(client, "m", "Which word?", browser)
    assert out["end"] == "answered" and out["answer"] == "Exact Answer: kami" and out["requests"] == 3
    assert browser.calls == [("browser.search", {"query": "kami"}), ("browser.open", {"cursor": 0, "id": 2})]  # one call a turn
    assert out["turns"][0]["more_calls"] == 1 and out["calls"] == {"search": 1, "open": 1}
    assert convert.calls_of(out["messages"]) == browser.calls
    built = template.build_sequence(out["messages"])  # a student could be trained on it as it is
    assert built["text"] == template.render(out["messages"]) and 0 < built["supervised"] < built["tokens"]
    roles = [m["role"] for m in client.seen[2][0]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert client.seen[2][0][3]["tool_call_id"] == client.seen[2][0][2]["tool_calls"][0]["id"]


def test_the_turn_cap_and_an_empty_reply_end_the_episode():
    many = FakeClient([reply(calls=[("browser_search", {"query": "x"})]) for _ in range(4)])
    assert teacher.run_chat_episode(many, "m", "q", FakeBrowser(), max_turns=4)["end"] == "turn cap"
    none = FakeClient([reply(ok=False, error="empty reply")])
    assert teacher.run_chat_episode(none, "m", "q", FakeBrowser())["end"].startswith("no reply")


def test_a_link_number_sent_as_text_opens_the_link():
    client, browser = FakeClient([reply(calls=[("browser_open", {"cursor": "0", "id": "3", "num_lines": 40})]),
                                  reply(calls=[("browser_open", {"id": "https://example.org/3"})]),
                                  reply(text="Exact Answer: x")]), FakeBrowser()
    out = teacher.run_chat_episode(client, "m", "q", browser)
    assert browser.calls == [("browser.open", {"cursor": 0, "id": 3, "num_lines": 40}), ("browser.open", {"id": "https://example.org/3"})]
    assert convert.calls_of(out["messages"]) == browser.calls
    assert client.seen[1][0][2]["tool_calls"][0]["function"]["arguments"] == "{}"  # the API sees its own words again
