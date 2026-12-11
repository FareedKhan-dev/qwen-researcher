"""qrkit/paper.py: OpenResearcher's own numbers, each with the place it was read, and where they disagree.

Sources: the LaTeX of arXiv 2603.20278 v2 (`sections/5:10` is line 10 of its section 5 file), the project's
code (file and line), the dataset cards, and the project's two public web pages (read on Dec 9 2026, marked
"project page"). Nothing here is a result of ours. The notebook prints our measurements beside these.
"""

from __future__ import annotations

# what the paper reports: name -> (value, where it was read)
PAPER: dict[str, tuple[object, str]] = {
    # the pipeline
    "questions": (6102, "released data; 'roughly 6K', sections/4:27"),
    "gold documents": (10_000, "sections/4:44"),
    "corpus documents": (15_000_000, "sections/4:47"),
    "tries per question": (16, "appendix details:13"),
    "trajectories": (97_632, "released data; '97K+', sections/4:98"),
    "correct trajectories": (55_000, "sections/5:10"),
    "teacher GPUs": ("64 H100 for about 2 days", "appendix details:15"),
    "student GPUs": ("8 H100 for about 8 hours", "sections/5:10"),
    "training steps": (347, "sections/5:10"),
    # the trajectories
    "calls, all": (52.8, "tables/trajectory_stats:12"),
    "calls, success": (38.4, "tables/trajectory_stats:12"),
    "calls, failure": (71.7, "tables/trajectory_stats:12"),
    "median calls, success": (24.0, "sections/5:69"),
    "median calls, failure": (79.0, "sections/5:69"),
    "pass@1": (0.567, "sections/5:95"),
    "pass@2": (0.639, "img/passatk_bar.png"),
    "pass@16": (0.792, "sections/5:95"),
    # the results
    "BC+ student": (54.8, "tables/main_results:34"),
    "BC+ student's base": (20.8, "tables/main_results:25"),
}

# BrowseComp-Plus accuracy of every system in their Table 1 (tables/main_results:20-34)
TABLE1_BCPLUS = {"GPT-4.1": 36.4, "Claude-4-Opus": 36.8, "Gemini-2.5-Pro": 29.5, "Kimi-K2": 35.4, "DeepSeek-R1": 16.4,
                 "Nemotron-3-Nano (their base)": 20.8, "Tongyi DeepResearch": 44.5, "CutBill-30B-A3B": 30.3,
                 "OpenResearcher-30B": 54.8}

# RQ1: which trajectories the student learns from (tables/rq1_rq2_combined:14-16)
RQ1 = {"correct only": 54.81, "incorrect only": 55.06, "all": 54.46}
# RQ2: the corpus with and without the bootstrapped gold pages (tables/rq1_rq2_combined:30-31)
RQ2 = {"with gold pages": {"gold hit": 29.54, "trajectory accuracy": 56.86, "BC+": 54.81},
       "without gold pages": {"gold hit": 1.73, "trajectory accuracy": 43.81, "BC+": 6.35}}
# RQ4: the teacher with one, two or three tools (tables/rq4_rq5_combined:17-19)
RQ4 = {"search": {"accuracy": 43.86, "gold hit": 1.45, "first hit": 41.00, "calls": 70.57, "tokens": 80511.69},
       "search + open": {"accuracy": 56.39, "gold hit": 51.20, "first hit": 20.60, "calls": 53.56, "tokens": 58094.04},
       "search + open + find": {"accuracy": 62.17, "gold hit": 53.37, "first hit": 17.23, "calls": 49.97,
                                "tokens": 52248.64}}
# RQ5: does finding a gold page mean a right answer (tables/rq4_rq5_combined:34-37, sections/5:129)
RQ5 = {"P(correct | gold in a search page)": 61.84, "P(correct | gold page opened)": 86.72,
       "P(gold in a search page | correct)": 99.38, "P(gold page opened | correct)": 95.01}
RQ5_NO_OPEN = {"questions": 303, "accuracy": 7.9}


def rq5_implied(n: int = 830) -> dict:
    """The run behind RQ5, worked back from its own percentages: how many questions it answered correctly."""
    opened = n - RQ5_NO_OPEN["questions"]
    with_open = RQ5["P(correct | gold page opened)"] / 100 * opened
    without = RQ5_NO_OPEN["accuracy"] / 100 * RQ5_NO_OPEN["questions"]
    correct = with_open + without
    return {"opened": opened, "correct": round(correct), "accuracy": round(100 * correct / n, 2)}


# (what, one value, where, another value, where); the notebook prints them and never builds on a disputed number
INCONSISTENCIES: list[tuple[str, str, str, str, str]] = [
    ("training batch", "64", "sections/5:10", "60", "training script, project code"),
    ("learning rate", "no decay", "sections/5:10", "cosine to 5e-6, with warmup", "training script, project code"),
    ("how answers are scored", "exact match", "appendix details:19", "GPT-4.1 as a judge", "appendix details:22"),
    ("tokens per turn", "'maximum context length' 8,192", "appendix details:19", "8,192 new tokens", "deploy_agent.py"),
    ("turns per question", "up to 200", "appendix details:19", "at most 100 in the published run", "evaluation log"),
    ("results per search", "top 10", "appendix details:13", "20, the browser tool's fixed default",
     "gpt-oss simple_browser_tool.py:324"),
    ("teacher on BC+", "62.17", "tables/rq4_rq5_combined:19", "56.0 and 57.0", "project pages"),
    ("student on BC+", "54.8", "tables/main_results:34", "58.3 at 150 turns (RQ3's curve)", "img/chart1_hit_rate.png"),
    ("Tongyi DeepResearch on BC+", "44.5", "tables/main_results:29", "51.9", "img/teaser.png"),
    ("searches in failed runs", "48.8", "tables/trajectory_stats:13", "48.7", "sections/5:72"),
    ("corpus size", "15M documents, 10B tokens", "sections/4:47", "14,878,084 documents, 11B tokens", "corpus card"),
    ("trajectories", "97K+", "sections/4:98", "96K", "dataset card:2153"),
    ("correct trajectories", "about 55K", "sections/5:10", "55,824 and 55,302", "project page, text and table"),
    ("questions never solved", "over 20%", "sections/5:95", "over 30%", "project page"),
    ("malformed calls", "removed", "sections/4:98", "still there: we count them in Part C", "released data"),
    ("answers", "'concise, verifiable form'", "sections/4:27", "many are long: we measure them in Part C",
     "released data"),
    ("licence of the questions", "MIT", "dataset card:2116", "CC-BY-NC-4.0", "MiroVerse, the source"),
]
