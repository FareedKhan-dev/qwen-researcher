"""Humanizer scan (humanizer v3.1.0, 26 patterns) over the prose of blog.md.

Advisory: a hit marks a place to look at, not a verdict. Fenced code, @@CODE and @@OUT lines are skipped.
Run from the blog folder:
    python verify/humanizer_scan.py             every hit, grouped by pattern
    python verify/humanizer_scan.py --summary   counts only
    python verify/humanizer_scan.py --gate      exit 1 when a strong pattern still has a hit
    python verify/humanizer_scan.py OTHER.md    scan another file (blog.md beside verify/ by default)

Copied from the dynamic-workflow post with its pattern tables unchanged, plus one exemption shared with selfcheck.py
(the robust z-score is a statistic, so "robust" there is not the AI word). The scan now lives in scan() and
strong_hits(), so tests can call it, a missing or blank file prints "nothing to check yet", and a half-written
line (an image line with no closing bracket, a paragraph of bare markup) no longer crashes it.
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "blog.md"
NOTHING = "nothing to check yet"
# Words inside paired straight double quotes are a credited quotation, the source's own words, so a word or phrase
# pattern that falls wholly inside one is not reported (Fareed, Nov 16 2026: the opening quotes Crespo word for word).
# Sentence shapes still count, since the paragraph around the quote is ours. selfcheck.py and check_overlap.py agree.
QUOTED = re.compile(r'"[^"\n]*"')


# ------------------------------------------------------------------ split the source into prose units
def units(text):
    """(line, kind, text, next_kind) for every heading, paragraph, list item and image caption outside code."""
    out, para, start, fence = [], [], 0, False
    lines = text.splitlines()

    def following(i):
        """What the next non-blank source line after line i is."""
        for raw in lines[i:]:
            s = raw.strip()
            if not s:
                continue
            if s.startswith("```") or s.startswith("@@"):
                return "code"
            if s.startswith("#"):
                return "heading"
            if s.startswith("!["):
                return "image"
            if re.match(r"^(- |\d+\. )", s):
                return "item"
            return "text"
        return "end"

    def flush(i):
        nonlocal para
        if para:
            out.append((start, "para", " ".join(para), following(start - 1 + len(para))))
            para = []

    for i, raw in enumerate(lines, 1):
        s = raw.rstrip()
        if s.startswith("```"):
            flush(i)
            fence = not fence
            continue
        if fence:
            continue
        if s.startswith("@@") or not s.strip():
            flush(i)
            continue
        if s.startswith("#"):
            flush(i)
            out.append((i, "heading", s, following(i)))
        elif s.startswith("!["):
            flush(i)
            out.append((i, "image", s, following(i)))
        elif re.match(r"^(- |\d+\. )", s):
            flush(i)
            out.append((i, "item", s, following(i)))
        else:
            if not para:
                start = i
            para.append(s.strip())
    flush(len(lines) + 1)
    return out


def sentences(p):
    p = re.sub(r"\b(e\.g|i\.e|vs|etc)\.", lambda m: m.group(0).replace(".", "․"), p)
    parts = re.split(r"(?<=[.!?:])\s+(?=[A-Z`\"(*\[])", p)
    return [x.replace("․", ".") for x in parts if x.strip()]


# ------------------------------------------------------------------ the pattern tables: (section, name, regex, strength)
# strength: S = act on one sighting, W = weak alone
P = [
    (1, "not X but Y", r"\bnot (?:just|only|merely)\b|\b(?:it|this|that|these|they)(?: is|'s| was| does| did| do|n't| are)(?:n't| not)? (?:just|merely|only)\b.{0,60}\b(?:it|this|that)\b|\bnot [^.;:]{1,45}, but\b", "S"),
    (1, "X, not Y", r"\b[a-z]+, not (?:a |an |the |to |as |on |by |in )?[a-z]+", "S"),
    (1, "X rather than Y", r"\brather than\b", "S"),
    (1, "does not mean / is not", r"\b(?:does|do|did|is|are|was) not (?:mean|about|say|claim|suggest)\b|\b(?:isn't|aren't|doesn't) (?:about|mean)", "S"),
    (1, "clipped tail", r", no [a-z]+ing\b|, without [a-z]+ing\b", "W"),
    (2, "closer phrase", r"\b(?:that is the real|that distinction|read that again|let that sink|the message was clear|it was a lesson|this shows the importance|which is the point|and that is it)\b", "S"),
    (3, "deep saying", r"\b(?:the real question|at its core|in reality|what really matters|fundamentally|the deeper issue|the heart of|is the language of|the currency of|the architecture of|becomes a trap|not a tool)\b", "S"),
    (4, "staged run-up", r"\b(?:let's dive|let us dive|let's explore|let's break|let us explore|here's what you need|what you need to know|without further ado|heads up|quick note|honestly|here's the thing|the thing is|real talk|let's be honest)\b|^Look,", "S"),
    (5, "arguing with no one", r"\b(?:isn't (?:mainly )?about|i'm not saying|i am not saying|to be clear|don't get me wrong|this is not to say|some might say|a tempting approach|one might be tempted|an obvious approach|you might think|it would be easy to just)\b", "S"),
    (8, "dash", "[—–]| -- ", "S"),
    (9, "stacked qualifier", r"\b(?:to be fair|it's also possible|it is also possible|could potentially|might arguably|in some cases it may|this is an inference|arguably|perhaps|somewhat|relatively|fairly|quite|rather)\b", "W"),
    (10, "hyphen after noun", r"\b(?:is|are|was|were|be|been|looks|stays|remains) (?:[a-z]+-(?:quality|known|documented|term|time|facing|based|driven|level|wide|free|safe|only|ready)\b)", "W"),
    (12, "AI word", r"\b(?:actually|additionally|align(?:s|ed)? with|bolster(?:ed|s)?|crucial|deep dive|delve|enduring|enhanc(?:e|es|ed|ing|ement)|garner|highlight(?:s|ed|ing)?|interplay|intricate|intricacies|landscape|meticulous(?:ly)?|pivotal|quietly|robust|showcas(?:e|es|ed|ing)|tapestry|testament|underscor(?:e|es|ed|ing)|valuable|vibrant)\b", "S"),
    (12, "AI word (extra)", r"\b(?:leverag(?:e|es|ed|ing)|utili[sz](?:e|es|ed|ing)|seamless(?:ly)?|comprehensive|holistic|streamlin(?:e|es|ed|ing)|foster(?:s|ed|ing)?|empower(?:s|ed|ing)?|unlock(?:s|ed|ing)?|elevat(?:e|es|ed|ing)|realm|paradigm|synerg\w+|worth noting|important to note|game-chang\w+|cutting-edge|state-of-the-art|myriad|plethora|multifaceted|nuanced|notably|importantly|essentially|ultimately|indeed|moreover|furthermore|thus|hence|whereas|therefore|key (?:insight|takeaway|role|to)|navigat(?:e|es|ing))\b", "W"),
    (13, "inflated significance", r"\b(?:stands as|a pivotal|plays a key role|marking the|shaping the|underscores|reflects a broader|lasting legacy|setting the stage|evolving landscape|indelible|future outlook|future looks bright|exciting times|step in the right direction|continues to thrive)\b", "S"),
    (14, "vague association", r"\b(?:associated with|in association with|connected to|in connection with|linked to|tied to)\b", "W"),
    (15, "-ing rider", r", (?:highlighting|underscoring|emphasi[sz]ing|ensuring|reflecting|symboli[sz]ing|contributing to|cultivating|fostering|encompassing|showcasing|making|allowing|enabling|keeping|giving|leaving|turning|reminding)\b", "S"),
    (15, "which/a reminder rider", r", (?:a reminder|a sign|a symptom|an echo|proof) (?:that|of)\b|, which (?:keeps|makes|means|shows|proves|lets|gives|turns)\b", "W"),
    (16, "sales language", r"\b(?:rich|profound|exemplif\w+|commitment to|natural beauty|nestled|in the heart of|groundbreaking|renowned|featuring|diverse array|breathtaking|stunning|powerful|revolution\w*|supercharg\w+|first-class|world-class|best-in-class)\b", "S"),
    (17, "borrowed authority", r"\b(?:experts?|observers?|industry reports|some critics|several publications|studies show|research shows|researchers have|it is well known|widely (?:known|used|regarded))\b", "W"),
    (18, "avoids is/are/has", r"\b(?:serves as|stands as|functions as|operates as|marks a|represents a|boasts|offers|maintains a|refers to)\b", "S"),
    (22, "chatbot residue", r"\b(?:i hope this helps|of course!|certainly!|great question|you're absolutely right|would you like|want me to|should i continue|let me know)\b", "S"),
    (23, "knowledge limit", r"\b(?:as of \d|up to my last|specific details are limited|based on available|not publicly available|it is believed|not widely documented)\b", "S"),
    (25, "writing about the page", r"\b(?:was added to replace|generated from|compiled from|flagged rather than|the table below|this section is organi[sz]ed|as shown above|as mentioned earlier|as discussed above|in this section we)\b", "W"),
]
# statistics that share a word with a pattern, kept out of the scan the way selfcheck.py's STOCK_EXEMPT keeps them
EXEMPT = re.compile(r"\brobust(?= z\b)", re.I)      # the robust z-score, not the AI word "robust"
# aphorism shape: a short sentence built on a turn ("A can only X, while B Y", "X turns into Y")
APHORISM = re.compile(r"\b(?:only so far|can only ask|turns? into|becomes? a|is a guess|never come|the only|no more than)\b|\bcannot see\b", re.I)

SIGNPOST = re.compile(r"^(Now[ ,]|Next[ ,]|Then[ ,]|Here is|Here are|Here's|Let us|Let's|First[ ,]|Finally[ ,])")


def mark(s, m):
    return s[: m.start()] + "«" + s[m.start(): m.end()] + "»" + s[m.end():]


def clip(s, m, width=170):
    a = max(0, m.start() - width // 2)
    b = min(len(s), m.end() + width // 2)
    return ("..." if a else "") + mark(s, m)[a: b + 2] + ("..." if b < len(s) else "")


def scan(text):
    """(hits, stats) for one text. hits maps (section, name, strength) to [(line, snippet)], stats holds the
    counts the report prints: words, sentence lengths, connectors, paragraph openers and the strong total."""
    U = units(text)
    hits = defaultdict(list)          # (section, name, strength) -> [(line, snippet)]

    def add(sec, name, strength, line, snippet):
        hits[(sec, name, strength)].append((line, snippet))

    words_total = 0
    openers = Counter()
    sent_lens = []
    prev_kind = "start"
    for line, kind, t, nxt in U:
        was, prev_kind = prev_kind, kind                      # the unit before this one, for "follows a heading"
        plain = re.sub(r"`[^`]*`", "``", t)                    # inline code is not prose
        plain = re.sub(r"\]\([^)]*\)", "]", plain)             # link targets are not prose
        plain_nb = EXEMPT.sub("scaled", plain.replace("**", ""))
        if kind in ("para", "item", "image"):
            words_total += len(plain_nb.split())
        quoted = [q.span() for q in QUOTED.finditer(plain_nb)]   # a credited quotation: the source's words, not ours

        def ours(m):
            return not any(a <= m.start() and m.end() <= b for a, b in quoted)
        for sec, name, rx, st in P:
            for m in re.finditer(rx, plain_nb, re.I if sec not in (8,) else 0):
                if ours(m):
                    add(sec, name, st, line, clip(plain_nb, m))
        if kind in ("para", "item"):
            for m in APHORISM.finditer(plain_nb):
                if ours(m):
                    add(3, "aphorism shape", "W", line, clip(plain_nb, m))

        if kind == "para":
            ss = sentences(plain_nb)
            for x in ss:
                sent_lens.append(len(x.split()))
            # section 2: a one-sentence paragraph that is not the lead-in to code, and a short last sentence
            if len(ss) == 1 and len(ss[0].split()) < 16 and nxt not in ("code", "heading") and was != "heading":
                add(2, "one-line paragraph after content", "W", line, ss[0])    # a closer if it only repeats; a fact if it adds one
            if len(ss) >= 3 and len(ss[-1].split()) <= 9:
                add(2, "short closing sentence", "W", line, ss[-1])
            for x in ss[:-1]:
                if len(x.split()) <= 8 and re.match(r"(?:That|This|These|Those|It)\b", x):
                    add(2, "short That/This sentence", "W", line, x)
                if re.match(r"Only\b", x) and len(x.split()) <= 9:
                    add(2, "short 'Only ...' sentence", "W", line, x)
            if ss and re.match(r"Only\b", ss[-1]) and len(ss[-1].split()) <= 9:       # a paragraph of bare markup has no sentence
                add(2, "short 'Only ...' sentence", "W", line, ss[-1])
            if len(ss) >= 2:
                short_run = 0
                for x in ss:
                    short_run = short_run + 1 if len(x.split()) <= 5 else 0
                    if short_run >= 3:
                        add(2, "row of fragments", "S", line, " ".join(ss))
                        break
            # section 6: a list of three short items inside one sentence
            for x in ss:
                for m in re.finditer(r"\b([\w`'/. -]{3,34}), ([\w`'/. -]{3,34}),? (?:and|or) ([\w`'/. -]{3,34})\b", x):
                    items = [m.group(1), m.group(2), m.group(3)]
                    if all(len(i.split()) <= 5 for i in items) and "," not in m.group(0).replace(", ", "|", 2).split("|", 2)[-1]:
                        add(6, "triad", "W", line, clip(x, m))
                        break
            # section 7: repeated openings
            for a, b, c in zip(ss, ss[1:], ss[2:]):
                fa, fb, fc = (z.split()[0].lower() for z in (a, b, c))
                if fa == fb == fc:
                    add(7, "three openings the same", "S", line, f"{a[:40]} / {b[:40]} / {c[:40]}")
            for a, b in zip(ss, ss[1:]):
                if a.split()[:2] == b.split()[:2] and len(a.split()) > 3:
                    add(7, "two openings the same", "W", line, f"{a[:45]} / {b[:45]}")
            # section 19: bold inside running prose
            bolds = re.findall(r"\*\*([^*]+)\*\*", t)
            if len(bolds) > 1:
                add(19, "several bold spans in a paragraph", "W", line, "; ".join(bolds))
            # signposts at the start of a paragraph
            m = SIGNPOST.match(t)
            if m:
                openers[m.group(1).strip(" ,")] += 1
                add(4, "signpost opener", "W", line, t[:90])
        if kind == "heading":
            level = len(t) - len(t.lstrip("#"))
            title = t.lstrip("# ").strip()
            ws = title.split()
            if level == 3 and len(ws) > 1 and any(w[0].isupper() and w.lower() not in ("python", "pep") for w in ws[1:]):
                add(20, "### not sentence case", "W", line, title)
        if kind == "image":
            caption = re.match(r"!\[([^\]]*)\]", t)                # a half-written image line may have no closing bracket
            cap = caption.group(1) if caption else ""
            if re.match(r"^(One|Two|Three|Four|Five|Six|Seven|Ten|Eleven|Twelve|\d+) ", cap) and "," in cap:
                add(20, "caption 'N things, M things'", "W", line, cap)

    # section 24: the first sentence under a heading that restates it
    for (line, kind, t, nxt), nextu in zip(U, U[1:]):
        if kind == "heading" and nextu[1] == "para":
            title = re.sub(r"[^a-z ]", "", t.lower().lstrip("# "))
            first = sentences(nextu[2])[0].lower()
            tw = {w for w in title.split() if len(w) > 3}
            fw = set(re.sub(r"[^a-z ]", "", first).split())
            if len(first.split()) <= 8 or (tw and len(tw & fw) / len(tw) >= 0.5):
                add(24, "first sentence leans on the heading", "W", nextu[0], f"[{t.strip()}] {first[:110]}")

    # long sentences
    long_ones = [(l, x) for l, k, t, n in U if k == "para" for x in sentences(re.sub(r"`[^`]*`", "``", t)) if len(x.split()) > 38]
    for l, x in long_ones:
        add(11, "very long sentence", "W", l, f"{len(x.split())} words: {x[:110]}")

    cs = Counter()
    for line, kind, t, nxt in U:
        if kind in ("para", "item"):
            cs[", so"] += len(re.findall(r", so\b", t))
            cs[", which"] += len(re.findall(r", which\b", t))
            cs[", and"] += len(re.findall(r", and\b", t))
            cs["therefore"] += len(re.findall(r"\btherefore\b", t, re.I))
            cs["Here is/are"] += len(re.findall(r"\bHere (?:is|are)\b", t))
            cs["bold spans"] += len(re.findall(r"\*\*[^*]+\*\*", t))
    strong = sum(len(items) for (sec, name, st), items in hits.items() if st == "S")
    stats = {"words": words_total, "sent_lens": sent_lens, "connectors": dict(cs), "openers": dict(openers), "strong": strong}
    return hits, stats


def strong_hits(text):
    """How many strong-pattern hits the text still has (what --gate fails on)."""
    return scan(text)[1]["strong"]


def report(hits, stats, summary=False):
    for key in sorted(hits, key=lambda k: (k[0], k[1])):
        sec, name, st = key
        items = hits[key]
        print(f"§{sec:<2} {name:<38} [{st}] {len(items)}")
        if not summary:
            for line, snip in items:
                print(f"     L{line:<4} {snip}")
    sent_lens = stats["sent_lens"]
    mean = sum(sent_lens) / max(1, len(sent_lens))
    print(f"\nprose words {stats['words']}, sentences in paragraphs {len(sent_lens)}, mean {mean:.1f} words, under 8 words {sum(x < 8 for x in sent_lens)}")
    print("connectors:", stats["connectors"], "| paragraph openers:", stats["openers"])
    print(f"strong hits left: {stats['strong']}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except AttributeError:
        pass
    src = Path(next((a for a in argv if not a.startswith("--")), DEFAULT))
    text = src.read_bytes().decode("utf-8", errors="replace") if src.is_file() else ""
    if not text.strip():
        print(NOTHING)
        return 0
    hits, stats = scan(text)
    report(hits, stats, summary="--summary" in argv)
    return 1 if "--gate" in argv and stats["strong"] else 0


if __name__ == "__main__":
    sys.exit(main())
