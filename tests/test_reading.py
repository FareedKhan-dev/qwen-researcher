"""The second harness, rule by rule, with a scripted model and a library of 30 small pages."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qrkit import agent, reading, template
from qrkit.browser import passages
from qrkit.browser.backend import Corpus

QUESTION = "Which keeper, born on an island, lit the northern lighthouse for the first time?"


class Ranked:
    """A search engine that always returns the pages in the same order."""

    def __init__(self, ids):
        self.ids, self.asked = ids, []

    def search(self, query, topn):
        self.asked.append((query, topn))
        return [(d, 1.0) for d in self.ids[:topn]]


class Script:
    """Plays the searcher from a list of texts. The reader answers by a rule, the writer with a fixed message."""

    def __init__(self, texts, note=lambda task: "Facts: none\nAnswer: none\nMatch: none", final="Explanation: e\nExact Answer: Ada\nConfidence: 40%", plans=()):
        self.texts, self.note, self.final, self.plans = list(texts), note, final, list(plans)
        self.prompts, self.read, self.writer_tasks, self.planner_tasks, self.seeds = [], [], [], [], []

    def turn(self, ids, max_new, seed):
        self.prompts.append(list(ids))
        self.seeds.append(seed)
        text = self.texts.pop(0)
        out = template.encode(text)
        if len(out) > max_new:
            return out[:max_new], None, "length"
        return out, (out[-1] if out[-1] in template.STOP_IDS else template.IM_END), "stop"

    def replies(self, talks, *, thinking, max_tokens, role, seed):
        if role == "writer":
            self.writer_tasks.append(talks[0][1]["content"])
            assert thinking
            return [self.final]
        if role == "planner":
            self.planner_tasks.append(talks[0][1]["content"])
            assert thinking
            return [self.plans.pop(0)]
        assert not thinking
        self.read.append([t[1]["content"] for t in talks])
        return [self.note(t[1]["content"]) for t in talks]


def search(query, thought="I look for it."):
    return f"{thought}\n</think>\n\n" + template.call_text("browser.search", {"query": query})


def open_link(k, thought="I open it."):
    return f"{thought}\n</think>\n\n" + template.call_text("browser.open", {"id": k})


ANSWER = "It fits.\n</think>\n\nExplanation: it fits [1]\nExact Answer: Grace\nConfidence: 90%"


@pytest.fixture()
def corpus(tmp_path):
    ids = [f"d{i}" for i in range(30)]
    texts = [f"---\ntitle: Page {i}\n---\nThis is page number {i} about towers and keepers." for i in range(30)]
    texts[7] = "---\ntitle: The keeper\n---\nGrace was born on an island and lit the northern lighthouse for the first time in 1871."
    pq.write_table(pa.table({"docid": ids, "url": [f"http://x/{i}" for i in range(30)], "text": texts}), tmp_path / "c.parquet")
    return Corpus([tmp_path / "c.parquet"])


RANKER = passages.Ranker({"the": 90, "about": 50, "lighthouse": 2}, 100)


def gold_note(task):
    if "Grace was born" in task:
        return "Facts: Grace, born on an island, lit the northern lighthouse in 1871\nAnswer: Grace\nMatch: strong"
    return "Facts: none\nAnswer: none\nMatch: none"


def play(corpus, texts, note=gold_note, plans=(), **kw):
    model, engine = Script(texts, note, plans=plans), Ranked([f"d{i}" for i in range(30)])
    res = reading.run_question(QUESTION, model, corpus, engine, RANKER, reading.Settings(**({"sweep": 0, "replan": 0, "first_pages": 0, "last_step": "notes"} | kw)))
    return res, model, engine


def text_of(ids):
    return template.tokenizer().decode(ids)


def test_each_search_reads_its_best_unread_pages_and_a_repeat_goes_deeper(corpus):
    res, model, _ = play(corpus, [search("keeper of the lighthouse"), search("keeper of the lighthouse"), ANSWER])
    first, second = ([d for d, _ in e["read"]] for e in res["calls_log"])
    assert first == ["d0", "d1", "d2", "d3", "d4"] and second == ["d5", "d6", "d7", "d8", "d9"]
    assert res["answer"].endswith("Confidence: 90%") and res["by"] == "searcher" and res["end"] == "answered"
    assert res["pages_read"] == 10 and not model.writer_tasks
    page = text_of(model.prompts[2])  # what the searcher sees after its second search
    assert "Read: Grace, born on an island, lit the northern" in page and "Possible answer: Grace" in page
    assert page.index("The keeper") < page.index("Read: nothing on the question.", page.index("The keeper"))


def test_the_note_comes_back_short_when_its_page_is_found_again(corpus):
    texts = [search("keeper of the lighthouse"), search("keeper of the lighthouse"), search("island births 1871 register"), ANSWER]
    res, model, engine = play(corpus, texts)
    engine_page = text_of(model.prompts[3]).split("</tool_response>")[-2]
    assert "Read before (strong match). Possible answer: Grace" in engine_page
    again = [d for d, _ in res["calls_log"][2]["read"]]
    assert again[0] == "d0" and again[1:] == ["d10", "d11", "d12", "d13"]  # one rejected page gets a second chance
    assert next(n for n in res["notes"] if n["docid"] == "d0")["reads"] == 2


def test_a_thought_past_its_limit_ends_in_a_search(corpus):
    endless = "I go round in circles. " * 600
    res, model, engine = play(corpus, [endless, "northern lighthouse keeper\n</parameter>\n</function>\n</tool_call>", ANSWER])
    assert res["turns"][0]["forced"] and res["calls_log"][0]["args"] == {"query": "northern lighthouse keeper"}
    assert engine.asked[0][0] == "northern lighthouse keeper"
    kept = text_of(model.prompts[1])
    assert kept.endswith("<parameter=query>\n") and kept.count("I go round in circles.") < 80
    assert model.seeds[1].endswith(":forced")
    # the context holds exactly what the model was shown plus what it wrote
    assert model.prompts[2][:len(model.prompts[1])] == model.prompts[1]


def test_an_answer_cut_after_its_thought_gets_to_finish(corpus):
    long = "It fits.\n</think>\n\nExplanation: " + "because it fits. " * 500
    res, _, _ = play(corpus, [long, "\nExact Answer: Grace\nConfidence: 80%"])
    assert res["end"] == "answered" and res["answer"].endswith("Confidence: 80%")


def test_text_without_a_call_is_no_answer_until_it_says_so(corpus):
    res, model, _ = play(corpus, ["Hm.\n</think>\n\nI will search now.", search("keeper"), ANSWER])
    assert [t["kind"] for t in res["turns"]] == ["miss", "call", "answer"]
    assert reading.NUDGE in text_of(model.prompts[1]) and text_of(model.prompts[1]).endswith("<|im_start|>assistant\n<think>\n")
    res, model, _ = play(corpus, ["Hm.\n</think>\n\nI do not know."] * 3)
    assert res["end"] == "no call" and res["by"] == "writer"


def test_the_writer_answers_from_the_notes_when_the_calls_are_gone(corpus):
    res, model, _ = play(corpus, [search("keeper"), search("keeper"), search("towers")], max_calls=3)
    assert res["end"] == "call limit" and res["by"] == "writer" and "Exact Answer: Ada" in res["answer"]
    task = model.writer_tasks[0]
    assert "1. The keeper: Grace, born on an island" in task and "Possible answer: Grace" in task and "Page 3" not in task
    assert "(You have 2 calls left.)" in text_of(model.prompts[1]) and "(You have 1 call left.)" in text_of(model.prompts[2])


def test_the_same_search_over_and_over_is_answered_with_a_notice_and_then_ended(corpus):
    res, model, engine = play(corpus, [search("keeper")] * 7, max_calls=40)
    assert [e.get("notice") for e in res["calls_log"]] == [None, None, "same search", "same search", "same search"]
    assert res["end"] == "stuck" and len(engine.asked) == 2 and res["by"] == "writer"


def test_planned_searches_run_first_and_look_like_turns_of_the_searcher(corpus):
    plan = "1. keeper born on an island\n2) \"first lighting of a northern lighthouse\"\n- keeper born on an island\nSearches:\n3. who lit it in 1871"
    res, model, engine = play(corpus, [ANSWER], plans=[plan], sweep=4, ask_whole=True)
    assert [q for q, _ in engine.asked] == [QUESTION, "keeper born on an island", "first lighting of a northern lighthouse", "who lit it in 1871"]
    assert [e["planned"] for e in res["calls_log"]] == [True] * 4 and res["generated_tokens"] == len(template.encode(ANSWER))
    assert len(model.planner_tasks) == 1 and "Write 3 searches" in model.planner_tasks[0] and "already run" not in model.planner_tasks[0]
    seen = text_of(model.prompts[0])
    assert seen.count("<tool_response>") == 4 and f"{reading.SIDE}\n</think>\n\n<tool_call>" in seen and seen.endswith("<|im_start|>assistant\n<think>\n")
    # token for token what training would have built from the same turns
    turns = [{"role": "system", "content": reading.system_prompt(reading.Settings())}, {"role": "user", "content": f"Question: {QUESTION}"}]
    first = template.encode(template.prefix_text(turns)) + template.encode(f"{reading.WHOLE}\n</think>\n\n" + template.call_text("browser.search", {"query": QUESTION}))
    assert model.prompts[0][:len(first)] == first


def test_a_stuck_searcher_gets_new_searches_from_a_planner_that_sees_the_notes(corpus):
    texts = [search("keeper")] * 3 + [ANSWER]
    res, model, engine = play(corpus, texts, plans=["births on the island\nthe lamp of 1871"], replan=2)
    assert [(e["args"]["query"], e["planned"], e.get("notice")) for e in res["calls_log"]] == [
        ("keeper", False, None), ("keeper", False, None), ("keeper", False, "same search"), ("births on the island", True, None), ("the lamp of 1871", True, None)]
    assert "- keeper" in model.planner_tasks[0] and "Grace, born on an island" in model.planner_tasks[0] and res["plans"] == 1 and res["end"] == "answered"


def test_the_planner_helps_at_most_so_many_times(corpus):
    res, _, _ = play(corpus, [search("keeper")] * 30, plans=["one way in\nanother way in"] * 2, replan=2, max_replans=1)
    assert res["plans"] == 1 and res["end"] == "stuck"


def test_an_instruction_copied_into_a_line_is_no_answer():
    n = reading.parse_note("Facts: Grace, 1871\nAnswer: the answer to the question, only if this page states it, or none\nMatch: strong")
    assert n == {"match": "strong", "facts": "Grace, 1871", "answer": ""}


def test_a_page_shown_twice_is_replaced_by_a_notice(corpus):
    res, model, _ = play(corpus, [search("keeper"), open_link(0), template_open_again(), ANSWER])
    assert [e.get("notice") for e in res["calls_log"]] == [None, None, "same page"]
    assert res["calls_log"][1]["opened"] is not None
    assert "You have already seen exactly this page, as [1]." in text_of(model.prompts[3])


def template_open_again():
    return "Again.\n</think>\n\n" + template.call_text("browser.open", {"cursor": 1, "loc": 0})


def test_when_every_page_of_a_search_is_read_the_searcher_is_told(corpus):
    texts = [search(f"keeper {w}") for w in ("a1", "b2", "c3")] + [ANSWER]
    res, model, _ = play(corpus, texts, note=lambda task: "Facts: a tower\nAnswer: none\nMatch: some", per_search=15, depth=30)
    assert [len(e["read"]) for e in res["calls_log"]] == [15, 15, 0] and len(res["notes"]) == 30
    assert res["calls_log"][2]["notice"] == "nothing left" and reading.NOTHING_LEFT in text_of(model.prompts[3])


def test_notes_are_read_from_what_small_models_write():
    n = reading.parse_note("**Facts:** Born 1950 in Oslo\n**Answer:** None stated.\n**Match:** some (one clue)")
    assert n == {"match": "some", "facts": "Born 1950 in Oslo", "answer": ""}
    for empty in ("none", "None.", "N/A", "not stated on this page", "None (the page does not say)", "No answer given", "unknown", "", "nothing on this page fits"):
        assert reading.parse_note(f"Facts: x\nAnswer: {empty}\nMatch: some")["answer"] == "", empty
    for real in ("Nonesuch Press", "Norway", "Not Without My Daughter", "No Country for Old Men", "Nathan", "1871", "Unknown Pleasures"):
        assert reading.parse_note(f"Facts: x\nAnswer: {real}\nMatch: some")["answer"] == real
    assert reading.parse_note("Facts: none\nAnswer: none\nMatch: none") == {"match": "none", "facts": "", "answer": ""}
    assert reading.parse_note("Facts: wrote three novels\nand a play\nAnswer: N/A\nMatch: Strong") == {
        "match": "strong", "facts": "wrote three novels and a play", "answer": ""}
    assert reading.parse_note("Clues: born on an island\nFacts: Grace, 1871\nAnswer: Grace\nMatch: strong")["facts"] == "born on an island. Grace, 1871"
    assert reading.parse_note("The page is about a river.")["match"] == "none"
    assert "【" not in reading.parse_note("Facts: see 【3†x】\nMatch: some")["facts"]


def test_a_long_page_keeps_its_start_and_its_best_passages():
    filler = "The committee met again and nothing was decided on that day. " * 400
    body = "This is the start of the page. " + filler + "Grace lit the northern lighthouse in 1871. " + filler
    text = reading.page_for_reader(body, "northern lighthouse", QUESTION, RANKER, 1000)
    assert text.startswith("This is the start of the page.") and "Grace lit the northern lighthouse in 1871." in text
    assert len(template.encode(text)) <= 1100
    assert reading.page_for_reader("short page", "x", QUESTION, RANKER, 1000) == "short page"


def test_the_prompt_is_the_sealed_one_plus_one_paragraph():
    from qrkit import convert

    new, old = reading.system_prompt(reading.Settings()), convert.system_prompt()
    note = reading.READING.format(calls=reading.Settings().max_calls)
    assert new.replace(f"{note}\n\n", "") == old


def test_the_first_search_is_the_question_itself_and_reads_far_down_its_list(corpus):
    res, model, engine = play(corpus, [search("towers of 1871"), ANSWER], sweep=1, ask_whole=True, first_pages=25)
    assert engine.asked[0] == (QUESTION, 50) and not model.planner_tasks
    assert [len(e["read"]) for e in res["calls_log"]] == [25, 5] and len(model.read[0]) == 25
    assert "The researcher has just searched for: the question itself" in model.read[0][0] and model.read[0][0].count(QUESTION) == 1
    page = text_of(model.prompts[0])
    assert "Read: Grace, born on an island" in page and page.count("Read: nothing on the question.") == reading.ReadingBackend.TITLES
    assert "19 more pages were read" in page  # 24 were turned down, five of them are named


def test_notes_from_another_run_are_used_again_for_the_same_first_search_only(corpus):
    from dataclasses import replace

    model, engine = Script([search("towers"), ANSWER], gold_note), Ranked([f"d{i}" for i in range(30)])
    known = {f"d{i}": {"title": f"Page {i}", "match": "some" if i == 1 else "none", "facts": "known fact" if i == 1 else "", "answer": ""} for i in range(8)}
    s = replace(reading.Settings(), sweep=1, first_pages=10, replan=0)
    res = reading.run_question(QUESTION, model, corpus, engine, RANKER, s, known=known)
    assert [len(x) for x in model.read] == [2, 5] and res["pages_read"] == 7, "eight of the first ten pages were known"
    assert [d for d, _ in res["calls_log"][0]["read"]] == [f"d{i}" for i in range(10)] and "Read: known fact" in text_of(model.prompts[0])


def test_every_call_the_searcher_writes_is_parsed_as_in_the_test():
    parsed = agent.parse_turn(search("a b"))
    assert parsed["calls"] == [("browser.search", {"query": "a b"})]


def test_without_a_reader_each_page_gives_its_best_passage(corpus):
    res, model, _ = play(corpus, [search("northern lighthouse"), search("northern lighthouse"), ANSWER], reader_prompt="passage")
    assert not model.read and res["pages_read"] == 0 and len(res["notes"]) == 10
    assert "Read: Grace was born on an island and lit the northern" in text_of(model.prompts[2])


def test_the_tournament_ranks_pages_by_wins_and_survives_a_silent_judge(corpus):
    class Judge(Script):
        def replies(self, talks, *, thinking, max_tokens, role, seed):
            out = []
            for t in talks:
                a, b = t[1]["content"].split("Page B:")
                out.append("A: x\nB: y\nBetter: A" if "Grace was born" in a else "A: x\nB: y\n**Better: Page B**" if "Grace was born" in b else "I cannot tell")
            return out

    notes = [reading.Note(docid=f"d{i}", title=f"Page {i}", match="some", facts="towers", answer="", query="q", search=1) for i in range(12)]
    order, wins = reading.tournament(QUESTION, notes, Judge([]), corpus, RANKER, "0")
    assert [n.docid for n in order][:2] == ["d7", "d0"] and wins == [8] + [0] * 8 and len(order) == 9
    assert reading.winner("Better: B") == "B" and reading.winner("better: page a.") == "A" and reading.winner("Both are poor") == ""
    assert reading.tournament(QUESTION, [], Judge([]), corpus, RANKER, "0") == ([], [])


def test_the_last_step_compares_the_pages_and_hands_the_writer_the_winners(corpus):
    class Judge(Script):
        def replies(self, talks, *, thinking, max_tokens, role, seed):
            if "You compare two pages" in talks[0][0]["content"]:
                return ["Better: A" if "Grace was born" in t[1]["content"].split("Page B:")[0] else "Better: B" for t in talks]
            return super().replies(talks, thinking=thinking, max_tokens=max_tokens, role=role, seed=seed)

    model = Judge([search("keeper"), search("keeper")], lambda task: "Facts: a tower\nAnswer: none\nMatch: some")
    res = reading.run_question(QUESTION, model, corpus, Ranked([f"d{i}" for i in range(30)]), RANKER,
                               reading.Settings(sweep=0, replan=0, first_pages=0, max_calls=2))
    assert res["by"] == "writer" and res["order"][0] == "d7" and res["wins"][0] == max(res["wins"]) and len(res["order"]) == 9
    assert model.writer_tasks[0].index("Grace was born on an island") < model.writer_tasks[0].index("Page 2:") and "Page 4:" not in model.writer_tasks[0]


def test_the_plain_last_step_hands_the_writer_the_three_best_pages_without_a_tournament(corpus):
    def note(task):
        return "Facts: Grace lit it\nAnswer: Grace\nMatch: some" if "Grace was born" in task else "Facts: a tower\nAnswer: none\nMatch: some"

    model = Script([search("keeper"), search("keeper")], note)
    res = reading.run_question(QUESTION, model, corpus, Ranked([f"d{i}" for i in range(30)]), RANKER,
                               reading.Settings(sweep=0, replan=0, first_pages=0, max_calls=2, last_step="top3"))
    task = model.writer_tasks[0]
    assert res["by"] == "writer" and res["order"] == [] and not any("Page A:" in t for batch in model.read for t in batch)
    assert task.index("Page 1: The keeper\nGrace was born on an island") < task.index("Page 2: Page 0") < task.index("Page 3: Page 1") and "Page 4:" not in task
    with pytest.raises(ValueError):
        reading.Settings(last_step="tournaments")


def test_the_rule_for_the_last_step_takes_the_cheapest_within_two_answers_of_the_best():
    choose = reading.choose_last_step
    assert choose({"notes": 9, "top3": 12.5, "tournament": 13}) == "top3"
    assert choose({"notes": 11, "top3": 12, "tournament": 13}) == "notes", "exactly two answers behind still counts as level"
    assert choose({"notes": 8, "top3": 10.5, "tournament": 13}) == "tournament"
    assert choose({"notes": 14, "top3": 9, "tournament": 10}) == "notes"


def test_the_writer_gets_the_text_of_the_winning_pages(corpus):
    model = Script([])
    notes = [reading.Note(docid=f"d{i}", title=f"Page {i}", match="some", facts=f"fact {i}", answer="", query="q", search=1) for i in range(6)]
    win = reading.Note(docid="d7", title="The keeper", match="some", facts="x", answer="", query="q", search=1)
    reading.answer_from_pages(QUESTION, notes, model, corpus, RANKER, "0", pages=2, ranked=[win])
    task = model.writer_tasks[0]
    assert "Page 1: The keeper\nGrace was born on an island" in task and "Page 2: Page 0\nThis is page number 0" in task and "- Page 1: fact 1" in task
