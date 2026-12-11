"""qrkit/reading.py: the second harness. One model in four roles: it plans, it searches, it reads, and it writes.

In the test the page with the answer was on the results screen for 24 of 34 questions, and the untrained model opened
it on 6 (D31). Here nobody has to pick a page from a preview of 180 characters:

  the planner   turns the question's clues into searches from different sides, in a context of its own. They are run
                before the searcher's first turn, and again whenever the searcher is stuck.
  the reader    every search hands its best unread pages to the same model in a context of its own, which holds one
                page and the question. It writes a short note.
  the searcher  works as before, with the same three browser functions, and sees the notes in place of the previews.
                A page is read once, so a search that is run again goes further down the list instead of showing the
                same screen. A thought that goes past its limit is ended for it, with a search.
  the writer    answers when the searcher has no calls left, in a fresh context. The best pages are first compared in
                pairs against the question, and the writer gets the text of the three with the most wins.

The sealed test ran on `agent.run_episode`, which this module does not touch. The notes quote benchmark pages, so the
records stay in runs/ (git-ignored).
"""

from __future__ import annotations

import html as html_lib
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Protocol

from . import agent, config, template
from .browser import passages
from .browser.backend import BackendError, Corpus, CorpusBackend, parse_page, process_html, snippet
from .browser.render import Browser

# the setting Qwen used for its own language and agent benchmarks, and suggests for general tasks. The sealed test used
# temperature 0.6 without a penalty, which the model card suggests for precise coding
GENERAL = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}
STEADY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
LAST_STEPS = ("notes", "top3", "tournament")  # cheapest first: one call on the notes, one on three pages, 36 comparisons and that call


@dataclass(frozen=True)
class Settings:
    """Everything the harness can vary. One object per run, written into its record."""

    first_pages: int = 75  # pages read for the first search, the question itself (vm/depth.py: an answer page on 81% of 58 questions)
    per_search: int = 5  # unread pages read for every later search
    depth: int = 50  # how far down the list a search may go for them
    previews: int = 4  # unread results shown with their preview, as before
    max_calls: int = 30
    view_tokens: int = 1800  # how much of a page one screen shows; the sealed test showed 1,024
    max_turn: int = 1536  # 99% of the sealed test's turns that ended in a call took at most 857 tokens
    keep: int = 384  # what stays of a thought that went past the limit
    max_generated: int = 16384  # the searcher's tokens per question; half of the sealed limit, the reader uses the rest
    max_context: int = 60000
    page_tokens: int = 2000  # a longer page is cut to its start and its best passages
    note_tokens: int = 160
    reader_prompt: str = "facts"  # or "clues", or "passage": no reader, each page gives its best passage
    last_step: str = "tournament"  # what the writer gets: the three pages that win a tournament, the three best notes' pages ("top3"), or every note ("notes")
    write_always: bool = False  # also let the writer answer when the searcher did, to compare the two
    sweep: int = 1  # searches run before the searcher's first turn; more than one needs the planner
    ask_whole: bool = True  # the first of them is the question itself
    replan: int = 3  # searches planned when the searcher is stuck
    max_replans: int = 3
    sampling: dict = field(default_factory=lambda: dict(GENERAL))

    def __post_init__(self) -> None:
        if self.last_step not in LAST_STEPS:  # a misspelt name must not quietly run another last step
            raise ValueError(f"last_step {self.last_step!r} is none of {LAST_STEPS}")


def choose_last_step(right: dict[str, float], margin: float = 2.0) -> str:
    """The rule of D36, fixed before the lab ran: the last step with the most right answers per question set, unless a
    cheaper one comes within `margin` answers of it. `right` holds a score for every name in LAST_STEPS."""
    best = max(right[step] for step in LAST_STEPS)
    return next(step for step in LAST_STEPS if right[step] >= best - margin)


class Model(Protocol):
    """What the three roles need from a served model."""

    def turn(self, ids: list[int], max_new: int, seed: str) -> tuple[list[int], int | None, str]: ...

    def replies(self, talks: list[list[dict]], *, thinking: bool, max_tokens: int, role: str, seed: str) -> list[str]: ...


# ---- the reader -------------------------------------------------------------------------------------------

READER_SYSTEM = ("You read one page for a researcher who has to answer a hard question. The question describes its subject only "
                 "through clues. Report only what the page itself says, and never guess.")
_TASK = ("Question: {question}\n\nThe researcher has just searched for: {query}\n\nThe page: {title}\n---\n{text}\n---\n\n")
READER_PROMPTS = {
    "facts": _TASK + (
        "Write exactly three lines:\n"
        "Facts: what this page says that fits the question's clues or the search, with names, dates and numbers, in at most 40 words, or none\n"
        "Answer: the answer to the question, only if this page states it, or none\n"
        "Match: strong if the page fits at least two specific clues of the question, some if it fits one, none if it fits no clue"),
    "clues": _TASK + (
        "Check the question's clues against this page one by one. Then write exactly four lines:\n"
        "Clues: the clues this page confirms, each in a few words, or none\n"
        "Facts: the names, dates and numbers on this page that help with the question or the search, in at most 30 words, or none\n"
        "Answer: the answer to the question, only if this page states it, or none\n"
        "Match: strong if at least two specific clues are confirmed, some if one is, none if no clue is"),
}
_LINE = re.compile(r"^\W*(clues|facts|answer|match)\W*:\s*(.*)$", re.IGNORECASE)
_AFTER = r"(?:stated|given|mentioned|specified|available|found|applicable|provided|listed|identified|relevant|explicitly|directly|clear|enough|on|in|of|for|that|fits?|match(?:es)?)"
_NOTHING = re.compile(rf"^\W*(?:(?:none|nothing|not|no (?:answer|facts?|clues?|match|information|details?)|unknown)(?:\s+{_AFTER}\b.*)?|no|n/?a|null|(?:none|nothing|unknown)\s*[^\w\s].*)?\W*$",
                      re.IGNORECASE | re.DOTALL)
# a very small model sometimes copies the instruction into its line (seen in the rehearsal)
_ECHO = re.compile(r"^\W*(the answer to the question\b|what this page says\b|the clues this page confirms\b|the names, dates and numbers on this page\b)", re.IGNORECASE)
_MARKS = str.maketrans({"【": "[", "】": "]", "†": " "})  # the browser's link marks must not appear inside a note


@dataclass
class Note:
    """What the reader found on one page."""

    docid: str
    title: str
    match: str  # strong, some or none
    facts: str
    answer: str
    query: str  # the search it was read for
    search: int  # the number of that search
    reads: int = 1


def _short(text: str, limit: int) -> str:
    ws = text.translate(_MARKS).split()
    return " ".join(ws[:limit]) + (" ..." if len(ws) > limit else "")


def parse_note(text: str) -> dict:
    """The reader's lines as fields. A reply that names no match counts by whether it reports any facts."""
    got: dict[str, str] = {}
    last = None
    for raw in (text or "").strip().splitlines():
        line = raw.strip().strip("*")
        m = _LINE.match(line)
        if m:
            last = m.group(1).lower()
            got.setdefault(last, m.group(2).strip().strip("*").strip())
        elif last and line:
            got[last] = f"{got[last]} {line}".strip()
    clean = {k: "" if _NOTHING.match(v) or _ECHO.match(v) else v for k, v in got.items()}
    facts = ". ".join(x.rstrip(". ") for x in (clean.get("clues", ""), clean.get("facts", "")) if x)
    said = re.search(r"\b(strong|some|none)\b", got.get("match", ""), flags=re.IGNORECASE)
    match = said.group(1).lower() if said else ("some" if facts else "none")
    return {"match": match, "facts": _short(facts, 60), "answer": _short(clean.get("answer", ""), 20)}


def page_for_reader(body: str, query: str, question: str, ranker: passages.Ranker, limit: int) -> str:
    """The whole page when it fits, otherwise its start and the passages that fit the search and the question best."""
    ids = template.encode(body[:200_000])
    if len(ids) <= limit:
        return body.strip()
    tok, start = template.tokenizer(), limit * 2 // 5
    rest = passages.passages(tok.decode(ids[start:]), 120)
    room, chosen = limit - start, []
    for i in ranker.rank(passages.count(rest), passages.query_words(query, question)):
        n = len(template.encode(rest[i]))
        if n > room:
            break
        chosen.append(i)
        room -= n
    return "\n[...]\n".join([tok.decode(ids[:start]).strip()] + [rest[i] for i in sorted(chosen)])


class Reader:
    """Reads pages for one question and keeps the notes."""

    def __init__(self, model: Model, corpus: Corpus, ranker: passages.Ranker, question: str, settings: Settings, seed: str, known: dict | None = None):
        self.model, self.corpus, self.ranker, self.question, self.s, self.seed = model, corpus, ranker, question, settings, seed
        self.known = known or {}  # page -> its note from another run's first search, so two searchers start from the same notes
        self.notes: dict[str, Note] = {}
        self.pages_read = 0

    def talk(self, docid: str, query: str) -> tuple[str, list[dict]]:
        title, body = parse_page(docid, self.corpus.text(docid) or "")
        text = page_for_reader(body, query, self.question, self.ranker, self.s.page_tokens)
        looked_for = "the question itself" if query.strip() == self.question.strip() else query
        task = READER_PROMPTS[self.s.reader_prompt].format(question=self.question, query=looked_for, title=title, text=text)
        return title, [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": task}]

    def passage(self, docid: str, query: str) -> tuple[str, str]:
        """The page's title and the passage that fits the search and the question best."""
        title, body = parse_page(docid, self.corpus.text(docid) or "")
        parts = passages.passages(body[:200_000], 90)
        if not parts:
            return title, ""
        return title, parts[self.ranker.rank(passages.count(parts), passages.query_words(query, self.question))[0]]

    def read(self, docids: list[str], query: str, search: int) -> list[Note]:
        """One note per page, all pages of a search at once. A page the server failed on stays unread."""
        if not docids:
            return []
        if self.s.reader_prompt == "passage":
            out = []
            for d in docids:
                title, text = self.passage(d, query)
                self.notes[d] = Note(docid=d, title=title, match="some" if text else "none", facts=_short(text, 100), answer="", query=query, search=search)
                out.append(self.notes[d])
            return out
        same_search = query.strip() == self.question.strip()
        have = {d: self.known[d] for d in docids if same_search and d in self.known and d not in self.notes}
        ask = [d for d in docids if d not in have]
        talks = [self.talk(d, query) for d in ask]
        replies = self.model.replies([t for _, t in talks], thinking=False, max_tokens=self.s.note_tokens, role="reader", seed=f"{self.seed}:{search}") if ask else []
        fresh = {d: {"title": title} | parse_note(reply) for d, (title, _), reply in zip(ask, talks, replies) if reply.strip()}
        self.pages_read += len(fresh)
        out = []
        for d in docids:
            found = have.get(d) or fresh.get(d)
            if found:
                before = self.notes.get(d)
                self.notes[d] = Note(docid=d, query=query, search=search, reads=before.reads + 1 if before else 1, **found)
                out.append(self.notes[d])
        return out


# ---- a search that reads ----------------------------------------------------------------------------------

NOTHING_LEFT = "No unread page is left for this search. Search with other words, open a page, or give your answer."


def _other_words(a: str, b: str) -> bool:
    """Two searches look for different things when they share less than half of their words."""
    x, y = passages.content_words(a), passages.content_words(b)
    return len(x & y) < 0.5 * len(x | y) if x | y else False


class ReadingBackend(CorpusBackend):
    """The same library and search engine. A results page shows notes on the pages it just read."""

    def __init__(self, corpus: Corpus, searcher, reader: Reader, settings: Settings):
        super().__init__(corpus, searcher)
        self.reader, self.s = reader, settings
        self.searches = 0
        self.last_read: list[Note] = []

    def choose(self, hits: list[str], query: str, most: int) -> list[str]:
        """The pages to read now: the best unread ones. A page that was rejected gets one more chance when a search
        for something else puts it among its first three."""
        notes = self.reader.notes
        again = [d for d in hits[:3] if d in notes and notes[d].match == "none" and notes[d].reads < 2 and _other_words(query, notes[d].query)]
        return (again[:1] + [d for d in hits if d not in notes])[:most]

    async def search(self, query: str, topn: int = 20, session=None):
        most = self.s.first_pages if self.searches == 0 and self.s.first_pages else self.s.per_search
        hits = [str(d) for d, _ in self.searcher.search(query, max(self.s.depth, most))]
        hits = [d for d in hits if self.corpus.text(d) and self.corpus.url_of.get(d)]
        self.last_hits, self.last_read = hits[:topn], []
        if not hits:
            raise BackendError(f"No results returned for any query: {[query]}")
        self.searches += 1
        self.last_read = self.reader.read(self.choose(hits, query, most), query, self.searches)
        rows = self.rows(hits, query)
        items = "".join(f"<li><a href='{html_lib.escape(self.corpus.url_of[d], quote=True)}'>{html_lib.escape(t, quote=True)}</a> "
                        f"{html_lib.escape(x, quote=True)}</li>" for d, t, x in rows)
        unfit = sum(n.match == "none" for n in self.last_read) - self.TITLES
        more = f"<p>{unfit} more pages were read and say nothing on the question.</p>\n" if unfit > 0 else ""
        page = f"\n<html><body>\n<h1>Search Results</h1>\n<ul>\n{items}\n</ul>\n{more}</body></html>\n"
        return process_html(html=page, url=f"web-search://ts={self._tick()}", title=query, display_urls=True, session=session)

    NOTES, TITLES = 16, 5  # the most notes, and the most titles of rejected pages, on one screen

    def rows(self, hits: list[str], query: str) -> list[tuple[str, str, str]]:
        """(page, title, text) of each result line: new notes first, then earlier ones, unread pages, rejected pages."""
        notes, new = self.reader.notes, {n.docid for n in self.last_read}
        out = []
        for n in sorted((n for n in self.last_read if n.match != "none"), key=lambda n: (n.match != "strong", not n.answer))[:self.NOTES]:
            answer = f" Possible answer: {n.answer}" if n.answer else ""
            out.append((n.docid, n.title, f"Read: {n.facts or 'fits the question'}{answer}"))
        known = [notes[d] for d in hits[:10] if d in notes and d not in new and notes[d].match != "none"]
        for n in known[:3]:
            out.append((n.docid, n.title, f"Read before ({n.match} match).{f' Possible answer: {n.answer}' if n.answer else ''}"))
        for d in [d for d in hits if d not in notes][:self.s.previews]:
            title, body = parse_page(d, self.corpus.text(d) or "")
            try:
                text = snippet(query, body)
            except Exception:  # noqa: BLE001  any highlighter failure falls back to the page's start, as in the test
                text = body[:180]
            out.append((d, title, text))
        out.extend((n.docid, n.title, "Read: nothing on the question.") for n in [n for n in self.last_read if n.match == "none"][:self.TITLES])
        return out


# ---- the planner ------------------------------------------------------------------------------------------

PLANNER_SYSTEM = ("You plan searches for a hard question. The question describes its subject only through clues. The search engine compares meaning, "
                  "so a search works best when it reads like a line from the page it should find.")
PLANNER_TASK = (
    "Question: {question}\n\n{so_far}"
    "Write {n} searches that go for the subject from different sides. Each one takes one or two specific clues and leaves the others out, and no two "
    "use the same clue. Do not put the whole question into one search. Write one search per line and nothing else.")
SO_FAR = "Searches that were already run:\n{done}\n\nWhat the pages said so far:\n{notes}\n\nThese searches did not settle the question. "
_BULLET = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):])\s*")


def parse_plan(text: str, n: int, done: list[str]) -> list[str]:
    """One search per line, without numbers, quotes or repeats."""
    out, seen = [], {d.strip().lower() for d in done}
    for line in (text or "").splitlines():
        q = _BULLET.sub("", line).strip().strip("\"'`*“”").strip()
        if 2 <= len(q.split()) <= 40 and not q.endswith(":") and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:n]


def plan_searches(question: str, n: int, model: Model, seed: str, notes: list[Note] = (), done: list[str] = ()) -> list[str]:
    """Searches from the question alone, or from the question, the notes and what was already tried."""
    so_far = ""
    if done:
        kept = [x for x in notes if x.match != "none"][-12:]
        said = "\n".join(f"- {_short(x.title, 12)}: {_short(x.facts, 30)}" for x in kept) or "- nothing that fits"
        so_far = SO_FAR.format(done="\n".join(f"- {_short(d, 30)}" for d in list(dict.fromkeys(done))[-15:]), notes=said)
    talk = [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": PLANNER_TASK.format(question=question, so_far=so_far, n=n)}]
    return parse_plan(model.replies([talk], thinking=True, max_tokens=1024, role="planner", seed=f"{seed}:plan:{len(done)}")[0], n, list(done))


# ---- the searcher -----------------------------------------------------------------------------------------

READING = (
    "Every search also reads its best new pages for you. A result that begins with `Read:` tells you what that page says about "
    "the question, and `Possible answer:` what it would answer. Each note comes from a single page and can be wrong. "
    "The first search is the question itself, and many pages are read for it. Follow the most promising candidate from there: check it "
    "against the other clues with new searches, and open a page when a detail decides. A page is read once: the same search again reads "
    "the next pages down the list. You have {calls} calls. Answer as soon as one candidate fits the clues."
)
CLOSE = "\n</think>\n\n"
FORCED_SEARCH = CLOSE + "<tool_call>\n<function=browser.search>\n<parameter=query>\n"
NUDGE = ("That was neither a call nor a final answer. Make one call, or finish in the required format with the lines "
         "Explanation, Exact Answer and Confidence.")
SEEN = "You have already seen exactly this page, as [{cursor}]. Read on with a higher `loc`, search for something else, or give your answer."
SAME = "You have run this same search {n} times in a row. Search with other words, open a page, or give your answer."
# the thoughts in front of planned searches: the searcher finds them in its context as turns of its own
WHOLE, SIDE, AGAIN = "I start with the question as a whole.", "I go for the subject from another side.", "That did not settle it. I try another side."


def system_prompt(settings: Settings) -> str:
    """The sealed system prompt, with one paragraph on the notes."""
    return (f"{config.ANSWER_FORMAT}\n\n{config.BROWSER_DESCRIPTION}\n\n{READING.format(calls=settings.max_calls)}\n\n{config.DATE_LINE}")


def cut_thought(ids: list[int], keep: int) -> list[int]:
    """The first `keep` tokens of a thought, back to the last end of a sentence or line in them."""
    tok = template.tokenizer()
    text = tok.decode(ids[:keep], skip_special_tokens=False)
    end = max(text.rfind(". "), text.rfind(".\n"), text.rfind("?"), text.rfind("\n"))
    return template.encode(text[:end + 1].rstrip() if end > len(text) // 3 else text.rstrip())


def searcher_turn(model: Model, ids: list[int], room: int, s: Settings, seed: str) -> dict:
    """One turn. A thought past its limit is cut and ended with a search the model only has to word. A turn cut after
    its thought, in the middle of an answer, gets to finish."""
    first, stop_id, finish = model.turn(ids, min(s.max_turn, room), seed)
    used = len(first)
    if finish != "length":
        return {"ids": first, "stop_id": stop_id, "used": used, "forced": False}
    if template.THINK_END in first:
        more, stop_id, _ = model.turn(ids + first, 1024, seed + ":rest")
        return {"ids": first + more, "stop_id": stop_id, "used": used + len(more), "forced": False}
    head = cut_thought(first, s.keep) + template.encode(FORCED_SEARCH)
    more, stop_id, _ = model.turn(ids + head, 256, seed + ":forced")
    return {"ids": head + more, "stop_id": stop_id, "used": used + len(more), "forced": True}


def _body_of(result: str) -> str:
    """A page without its running number, to recognise it when it is shown a second time."""
    return re.sub(r"^\[\d+\]\s*", "", result)


def run_question(question: str, model: Model, corpus: Corpus, searcher, ranker: passages.Ranker, settings: Settings, seed: str = "0", known: dict | None = None) -> dict:
    """One question from its first planned search to an answer by the searcher or the writer."""
    s, tok, started = settings, template.tokenizer(), time.time()
    reader = Reader(model, corpus, ranker, question, s, seed, known)
    backend = ReadingBackend(corpus, searcher, reader, s)
    browser = Browser(backend, view_tokens=s.view_tokens)
    prompt = template.TokenPrompt([{"role": "system", "content": system_prompt(s)}, {"role": "user", "content": f"Question: {question}"}])
    turns, log, shown, calls = [], [], {}, Counter()
    generated, answer, end, misses, same, last_query, thought = 0, "", "call limit", 0, 0, None, ""
    queue: list[tuple[str, str]] = []  # planned searches, each with the thought in front of it
    asked: list[str] = []  # every search so far
    plans, cuts = 0, 0
    if s.sweep:
        queue = [(question, WHOLE)] if s.ask_whole else []
        queue += [(q, SIDE) for q in plan_searches(question, s.sweep - len(queue), model, seed)] if s.sweep > len(queue) else []

    def plan_again() -> bool:
        """The way out when the searcher is stuck: new searches from a planner that has not seen its context."""
        nonlocal plans
        if not s.replan or plans >= s.max_replans or queue:
            return bool(queue)
        plans += 1
        queue.extend((q, AGAIN) for q in plan_searches(question, s.replan, model, f"{seed}:{plans}", list(reader.notes.values()), asked))
        return bool(queue)

    while len(log) < s.max_calls:
        room, planned = min(s.max_context - len(prompt.ids), s.max_generated - generated), queue.pop(0) if queue else None
        if room < 512:
            end = "context limit" if s.max_context - len(prompt.ids) < 512 else "token limit"
            break
        if planned:
            t = {"ids": template.encode(f"{planned[1]}{CLOSE}" + template.call_text("browser.search", {"query": planned[0]})), "stop_id": None, "used": 0, "forced": False}
        else:
            t = searcher_turn(model, prompt.ids, room, s, f"{seed}:{len(turns)}")
        generated += t["used"]
        cuts += t["forced"]
        parsed = agent.parse_turn(agent._SPECIAL_TAIL.sub("", tok.decode(t["ids"], skip_special_tokens=False)))
        thought = thought if planned else parsed["reasoning"] or thought
        turn = {"t": round(time.time() - started, 1), "tokens": t["used"], "forced": t["forced"], "planned": bool(planned), "prompt": len(prompt.ids)}
        prompt.add_generation(t["ids"], t["stop_id"])
        if not parsed["calls"]:
            if "exact answer" in parsed["content"].lower():
                answer, end = parsed["content"], "answered"
                turns.append(turn | {"kind": "answer"})
                break
            misses += 1
            turns.append(turn | {"kind": "miss"})
            if misses >= 2 and not plan_again():
                end = "no call"
                break
            prompt.ids += template.encode(f"<|im_end|>\n<|im_start|>user\n{NUDGE}<|im_end|>\n<|im_start|>assistant\n<think>\n")
            continue
        misses = 0
        name, args = parsed["calls"][0]
        entry = {"name": name, "args": args, "planned": bool(planned)}
        query = str(args.get("query", "")).strip().lower() if name == "browser.search" else None
        same = same + 1 if query and query == last_query else 1
        last_query = query or last_query
        if query:
            asked.append(str(args["query"]).strip())
        if query and same >= 3:  # the second time the search reads further down its list, after that it is a loop
            if not plan_again() and same >= 6:
                end = "stuck"
                break
            result, entry["notice"] = SAME.format(n=same), "same search"
        else:
            result = browser.call(name, args)
            if name == "browser.search":
                entry.update(hits=list(backend.last_hits), read=[(n.docid, n.match) for n in backend.last_read])
                if not backend.last_read and not result.startswith("Error") and all(d in reader.notes for d in backend.last_hits):
                    result, entry["notice"] = f"{result}\n\n{NOTHING_LEFT}", "nothing left"
                    plan_again()
            else:
                entry["opened"] = corpus.id_of_url.get(browser.last_open_url) if browser.last_open_url else None
                body = _body_of(result)
                if body in shown:
                    result, entry["notice"] = SEEN.format(cursor=shown[body]), "same page"
                elif not result.startswith("Error"):
                    m = re.match(r"^\[(\d+)\]", result)
                    shown[body] = m.group(1) if m else "?"
        if t["forced"] and cuts % 2 == 0:  # every second thought that had to be cut
            plan_again()
        log.append(entry)
        calls[name.split(".")[-1]] += 1
        left = s.max_calls - len(log)
        if left in (10, 5, 3, 2, 1):
            result += f"\n\n(You have {left} call{'s' if left > 1 else ''} left.)"
        turns.append(turn | {"kind": "call", "name": name, "error": result.startswith(("Error", "An unexpected error", "Invalid"))})
        prompt.add_result(result)
    written, order, wins = "", [], []
    if not answer or s.write_always:
        notes = list(reader.notes.values())
        if s.last_step == "tournament" and best_notes(notes):
            order, wins = tournament(question, notes, model, corpus, ranker, seed)
            written = answer_from_pages(question, [], model, corpus, ranker, seed, pages=3, page_tokens=2000, ranked=order[:3])
        elif s.last_step == "top3" and best_notes(notes):
            written = answer_from_pages(question, [], model, corpus, ranker, seed, pages=3, page_tokens=2000, ranked=best_notes(notes)[:3])
        else:
            written = write_answer(question, notes, thought, model, seed)
    return {"answer": answer or written, "by": "searcher" if answer else "writer", "searcher_answer": answer, "writer_answer": written, "end": end,
            "turns": turns, "calls": dict(calls), "calls_log": log, "plans": plans, "cuts": cuts, "order": [n.docid for n in order], "wins": wins, "notes": [asdict(n) for n in reader.notes.values()], "pages_read": reader.pages_read,
            "generated_tokens": generated, "prompt_tokens": len(prompt.ids), "seconds": round(time.time() - started, 1), "ids": list(prompt.ids)}


# ---- the writer -------------------------------------------------------------------------------------------

WRITER_SYSTEM = ("You answer a hard question from a researcher's notes. Each note comes from one page, and some notes are wrong or about the "
                 "wrong subject. The question describes its subject through clues, and the right answer fits nearly all of them.")
WRITER_TASK = (
    "Question: {question}\n\nNotes from the pages the researcher read, the best matches first:\n{notes}\n\n"
    "The researcher's last thoughts: {thought}\n\n"
    "Compare the candidates with the clues and choose the one that fits most of them. Always commit to one answer, even when you are not sure. "
    "Reply in this format:\nExplanation: why this answer fits the clues, in at most 100 words\nExact Answer: the answer alone\n"
    "Confidence: between 0% and 100%")


def write_answer(question: str, notes: list[Note], thought: str, model: Model, seed: str, limit: int = 40) -> str:
    """The final message from the notes alone."""
    rank = {"strong": 0, "some": 1}
    kept = sorted((n for n in notes if n.match in rank), key=lambda n: (rank[n.match], not n.answer, n.search))[:limit]
    lines = [f"{i}. {_short(n.title, 15)}: {n.facts}{f' Possible answer: {n.answer}' if n.answer else ''}" for i, n in enumerate(kept, start=1)]
    task = WRITER_TASK.format(question=question, notes="\n".join(lines) or "(no page fitted the question)", thought=_short(thought, 200) or "none")
    talk = [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": task}]
    return model.replies([talk], thinking=True, max_tokens=2048, role="writer", seed=f"{seed}:writer")[0].strip()


# The notes alone are not enough. On the first 12 questions that went to the writer, a note named the right answer on 5 and
# the writer was right on 4 of them. On the other 7 it was always wrong, though a page with the answer was on its list on 5.
PAGES_TASK = (
    "Question: {question}\n\nThese pages are the best matches a researcher found. Some of them are about the wrong subject.\n\n{pages}\n\n"
    "Short notes on other pages:\n{notes}\n\n"
    "Work out what exactly the question asks for, which pages are about the right subject, and what they give as the answer. "
    "Always commit to one answer, even when you are not sure. Reply in this format:\n"
    "Explanation: why this answer fits the clues, in at most 100 words\nExact Answer: the answer alone\nConfidence: between 0% and 100%")


def best_notes(notes: list[Note]) -> list[Note]:
    """The notes that fit the question, strongest first, those with an answer before those without."""
    rank = {"strong": 0, "some": 1}
    return sorted((n for n in notes if n.match in rank), key=lambda n: (rank[n.match], not n.answer, n.search))


DUEL_SYSTEM = ("You compare two pages for a hard question. The question describes its subject through clues. At most one of the two pages "
               "is about that subject or gives the answer.")
DUEL_TASK = (
    "Question: {question}\n\nPage A: {a}\n\n---\n\nPage B: {b}\n\n---\n\n"
    "Which page is more likely to be about what the question describes, or to give its answer? Write exactly three lines:\n"
    "A: the specific clues page A confirms, and any it contradicts, in at most 30 words\n"
    "B: the specific clues page B confirms, and any it contradicts, in at most 30 words\n"
    "Better: A or B")


def winner(text: str) -> str:
    """"A", "B", or "" when a comparison names neither."""
    m = re.findall(r"better\W*:?\W*(?:page\s+)?\b([AB])\b", text or "", flags=re.IGNORECASE)
    return m[-1].upper() if m else ""


def tournament(question: str, notes: list[Note], model: Model, corpus: Corpus, ranker: passages.Ranker, seed: str, entrants: int = 9, page_tokens: int = 900) -> tuple[list[Note], list[int]]:
    """The best notes in a new order: every page is compared with every other once, and the pages are ranked by wins.
    Which page is shown first alternates, so a liking for the first place evens out."""
    field, shown = best_notes(notes)[:entrants], []
    for n in field:
        title, body = parse_page(n.docid, corpus.text(n.docid) or "")
        shown.append(f"{title}\n{page_for_reader(body, n.facts, question, ranker, page_tokens)}")
    pairs = [(i, j) if (i + j) % 2 else (j, i) for i in range(len(field)) for j in range(i + 1, len(field))]
    talks = [[{"role": "system", "content": DUEL_SYSTEM}, {"role": "user", "content": DUEL_TASK.format(question=question, a=shown[i], b=shown[j])}] for i, j in pairs]
    wins = [0] * len(field)
    for (i, j), reply in zip(pairs, model.replies(talks, thinking=False, max_tokens=180, role="reader", seed=f"{seed}:duel") if talks else []):
        w = winner(reply)
        if w:
            wins[i if w == "A" else j] += 1
    order = sorted(range(len(field)), key=lambda i: (-wins[i], i))
    return [field[i] for i in order], [wins[i] for i in order]


def answer_from_pages(question: str, notes: list[Note], model: Model, corpus: Corpus, ranker: passages.Ranker, seed: str, pages: int = 8, page_tokens: int = 1200,
                      ranked: list[Note] | None = None) -> str:
    """The final message from the text of the best pages, with the other notes beside it. `ranked` puts pages in front."""
    front = {n.docid for n in ranked or []}
    kept, texts = list(ranked or []) + [n for n in best_notes(notes) if n.docid not in front], []
    for i, n in enumerate(kept[:pages], start=1):
        title, body = parse_page(n.docid, corpus.text(n.docid) or "")
        texts.append(f"Page {i}: {title}\n{page_for_reader(body, n.facts, question, ranker, page_tokens)}")
    rest = "\n".join(f"- {_short(n.title, 12)}: {_short(n.facts, 35)}" for n in kept[pages:pages + 20]) or "- none"
    task = PAGES_TASK.format(question=question, pages="\n\n---\n\n".join(texts) or "(no page fitted the question)", notes=rest)
    talk = [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": task}]
    return model.replies([talk], thinking=True, max_tokens=2048, role="writer", seed=f"{seed}:pages")[0].strip()


CLOSE_TASK = (
    "Question: {question}\n\nThe page: {title}\n---\n{text}\n---\n\n"
    "Read the page closely. Then write exactly four lines:\n"
    "Asked for: what kind of thing the question wants as its answer, in a few words\n"
    "On this page: the one thing on this page that would be the answer if the page is about the right subject, or none\n"
    "Confirmed: how many of the question's clues this page confirms, as a number\n"
    "Contradicted: how many of them it contradicts, as a number")


def settings_record(settings: Settings) -> str:
    return json.dumps(asdict(settings), sort_keys=True)
