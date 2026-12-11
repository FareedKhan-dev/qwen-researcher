"""qrkit/config.py: paths, model ids, prices, budgets, protocol settings and the fixed prompt parts.

Every other module reads its settings here, so a number changes in one place only.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DATA = ROOT / "data"
RAW = DATA / "raw"
NOTES = ROOT / "notes"
STOP_FILE = ROOT / "STOP"  # create it and every paid call stops before it is sent

# ---- keys: read into memory at the first paid call, never written anywhere. Each path comes from the environment
CLAUDE_KEY_FILE = Path(os.environ.get("QR_CLAUDE_KEY_FILE", ROOT / "keys" / "claude_api_key.txt"))
QWEN_KEY_FILE = Path(os.environ.get("QR_QWEN_KEY_FILE", ROOT / "keys" / "qwen_api_key.txt"))
GPU_CLOUD_KEY_FILE = Path(os.environ.get("QR_GPU_CLOUD_KEY_FILE", ROOT / "keys" / "gpu_cloud_key.txt"))

# ---- Qwen on an OpenAI-compatible API, billed in credits per request. Outputs print short names only.
QWEN_BASE_URL = os.environ.get("QR_QWEN_BASE_URL", "")
_NS = os.environ.get("QR_QWEN_MODEL_PREFIX", "")  # the endpoint's model namespace, if it has one
Q27B = _NS + "Qwen3.8-27B"
QFLASH = _NS + "Qwen3.8-Flash-Next"
QPLUS = _NS + "Qwen3.7-Plus"
QMAX37 = _NS + "Qwen3.7-Max"
QWEN_PRICE = {Q27B: 0.2, QFLASH: 0.2, QPLUS: 0.2, QMAX37: 0.5}


def short(model: str) -> str:
    """The model name a reader sees, without any namespace."""
    return model.split("/")[-1]


# ---- Claude: USD per million tokens (input, output); cache reads as a share of input
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
CLAUDE_PRICE = {HAIKU: (0.10, 0.50), SONNET: (2.0, 10.0)}
CLAUDE_CACHE_READ = {HAIKU: 0.10, SONNET: 0.05}
CLAUDE_CACHE_WRITE = 1.25
BATCH_DISCOUNT = 0.5

# ---- budgets (his words, Dec 9): every one is a hard stop, with a sub-cap per stage (the `role`)
QWEN_CAP = 550.0  # his "around 400-600"
QWEN_SUBCAPS = {"probe": 5.0, "calibration": 70.0, "rule_audit": 45.0, "judge": 80.0, "teacher": 210.0, "first_sight": 20.0, "reading": 120.0}  # 40 moved from judge to teacher (D28), 20 added for D31, 120 for D34, 30 back from teacher (done at 204.4) to judge for D38; the total stays 550
CLAUDE_CAP = 20.0  # his "claude can be 20 dollar"
CLAUDE_SUBCAPS = {"probe": 0.5, "judge": 2.0, "dispute": 3.0, "teacher": 10.0}
BUDGETS = {"qwen": (QWEN_CAP, QWEN_SUBCAPS), "claude": (CLAUDE_CAP, CLAUDE_SUBCAPS)}
VM_PRICE_PER_HOUR = 0.50  # RTX-A6000 on demand (pricebook dump, Oct 29)
VM_HARD_STOP_HOURS = 14.35  # his "max 7-8 hours" (8.0 until Dec 10), plus 2 hours for D34, 3 for D36 and 2 for D38 (12.35 until D38): the watchdog deletes the VM here (running hours)
# where the VM's downloads land (vm/setup.sh, HF_HOME=~/qr/.hf-home)
VM_CORPUS_GLOB = "~/qr/.hf-home/hub/datasets--Tevatron--browsecomp-plus-corpus/snapshots/*/data/*.parquet"
VM_INDEX_GLOB = "~/qr/.hf-home/hub/datasets--Tevatron--browsecomp-plus-indexes/snapshots/*/qwen3-embedding-8b/*.pkl"

# ---- the models the GPU serves
STUDENT = "Qwen/Qwen3.5-4B"
EMBEDDER = "Qwen/Qwen3-Embedding-8B"
REHEARSAL = "Qwen/Qwen3.5-0.8B"
EMBED_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

# ---- seeds
SEED = 0
QUESTION_SEED = 20261209  # the BC+ permutation, sealed with the hypotheses
SELECTION_SEED = 20261210  # the training-selection order, sealed with the hypotheses

# ---- evaluation protocol (sealed; identical for base and trained)
MAX_TURNS = 100
MAX_NEW_TOKENS_PER_TURN = 4096  # sealed at 8,192; amendment 1 (Dec 10): 1 of 208 measured turns passed 2,048, a runaway
MAX_CONTEXT = 131072
MAX_GENERATED_PER_QUESTION = 32768  # sealed at 65,536; amendment 1
WALL_SAFETY_S = 3600
EMPTY_TURN_RESAMPLES = 1  # sealed at 3; amendment 1: four tries of one runaway turn burned 33K tokens
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.0, "repetition_penalty": 1.0}
TOPN = 10
SNIPPET_CHARS = 180
EVAL_BOX_S = 7200  # the box rule, replaced by LAUNCH_WINDOW_S (amendment 1); kept for the record
LAUNCH_STOP_BEFORE_S = 1200
LAUNCH_WINDOW_S = 4800  # launch for 80 minutes (amendment 4; 60 in amendment 3), then every launched question
# runs to its own limits
MAX_IN_FLIGHT = 8  # sealed at 10; amendment 1: 10 long contexts filled 91% of the KV pool and kept growing
KV_LAUNCH_FRACTION = 0.9  # a launch also waits while live contexts fill this share of the pool
KV_RESIDENT_FRACTION = 0.55  # running questions past this share wait between turns, youngest first (amendment 4;
# 0.8 in amendment 2 left too little room to read one conversation back in without pushing out another)

# ---- training (sealed)
LORA_R = 64
LORA_ALPHA = 128
LR = 1e-4
LR_MIN = 1e-5
BETAS = (0.9, 0.98)
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
TRAJ_PER_UPDATE = 8
WARMUP_UPDATES = 8
MAX_TRAIN_TOKENS = 32768
TRAIN_BOX_S = 5400  # 90 minutes (amendment 4; sealed at 135)
HELD_OUT = 30
TEACHER_DEMO_QUESTIONS = 20

# ---- data filters
SHORT_ANSWER_CHARS = 60
TFIDF_FLAG = 0.6
NGRAM = 13

# ---- the prompt parts, copied verbatim from the released trajectories (seed 42), which the teacher saw
DATE_LINE = "Current date: 2026-01-16"  # the system message's conversation_start_date
ANSWER_FORMAT = (
    "You are a deep research agent. You need to answer the given question by interacting with a search engine, "
    "using the search tool provided. Please perform reasoning and use the tool step by step, in an interleaved "
    "manner. You may use the search tool multiple times.\n"
    "Your response should be in the following format:\n"
    "Explanation: {{your explanation for your final answer. For this explanation section only, you should cite "
    "your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. "
    "For example, [20].}}\n"
    "Exact Answer: {{your succinct, final answer}}\n"
    "Confidence: {{your confidence score between 0% and 100% for your answer}}"
)
BROWSER_DESCRIPTION = (  # gpt-oss's browser tool description (Apache-2.0)
    "Tool for browsing.\n"
    "The `cursor` appears in brackets before each browsing display: `[{cursor}]`.\n"
    "Cite information from the tool using the following format:\n"
    "`【{cursor}†L{line_start}(-L{line_end})?】`, for example: `【6†L9-L11】` or `【8†L3】`.\n"
    "Do not quote more than 10 words directly from the tool output.\n"
    "sources=web"
)
TOOLS = [  # the three functions as the teacher saw them, as JSON schemas for the student's template
    {"type": "function", "function": {
        "name": "browser.search",
        "description": "Searches for information related to `query` and displays `topn` results.",
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string"},
            "source": {"type": "string"},
            "topn": {"type": "number", "default": 10}}}}},
    {"type": "function", "function": {
        "name": "browser.open",
        "description": (
            "Opens the link `id` from the page indicated by `cursor` starting at line number `loc`, showing "
            "`num_lines` lines.\nValid link ids are displayed with the formatting: `【{id}†.*】`.\n"
            "If `cursor` is not provided, the most recent page is implied.\n"
            "If `id` is a string, it is treated as a fully qualified URL associated with `source`.\n"
            "If `loc` is not provided, the viewport will be positioned at the beginning of the document or "
            "centered on the most relevant passage, if available.\n"
            "Use this function without `id` to scroll to a new location of an opened page."),
        "parameters": {"type": "object", "properties": {
            "cursor": {"type": "number", "default": -1},
            "id": {"type": ["number", "string"], "default": -1},
            "loc": {"type": "number", "default": -1},
            "num_lines": {"type": "number", "default": -1},
            "source": {"type": "string"},
            "view_source": {"type": "boolean", "default": False}}}}},
    {"type": "function", "function": {
        "name": "browser.find",
        "description": "Finds exact matches of `pattern` in the current page, or the page given by `cursor`.",
        "parameters": {"type": "object", "required": ["pattern"], "properties": {
            "cursor": {"type": "number", "default": -1},
            "pattern": {"type": "string"}}}}},
]
TOOL_NAMES = ("browser.search", "browser.open", "browser.find")
