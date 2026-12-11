# Reading notes: OpenResearcher (arXiv 2603.20278), its code, data and blogs

Copied verbatim from the approved plan (Dec 9 2026), so every paper fact the notebook cites has a home in the project.

## The deep read (done read-only, in this planning session)

**Read in full:**
- **The paper.** The LaTeX source of v2 (Sep 10 2026) and its diff against v1 (Mar 17 2026). That covers every section, table, prompt and case study, and all 15 figures, viewed as images.
- **Their Notion appendix**, through Notion's public page API.
- **The GitHub repo, every code file:** `deploy_agent.py`, `browser.py`, `backend.py`, `data_utils.py`, `eval.py`, `utils/*`, `scripts/*`, `setup.sh`, the docs and the README.
- **The training recipe** in the Megatron-LM fork `jdf-prog/Megatron-LM@openresearcher`: README, launch script, `materialize.py`, `pack.py`, the chat template, and 50 example records.
- **The Hugging Face cards and metadata** for the dataset, the corpus, the eval logs and the model.

**Checked against their numbers:**
- I streamed 300 real trajectories from three seeds.
- I recomputed their BrowseComp-Plus accuracy from their published eval log: 455 of 830 = 54.82%.

**Second pass (Dec 9, after his "go deeper"):**
- All 10 case studies, the main Notion blog and the appendix read in full (inconsistencies 14 to 21, the case-study table, and their recipe against ours, choice by choice).
- The Qwen3.5-4B config, tokenizer config and README read for exact sizes, stop ids (no `generation_config.json`) and Qwen's own sampling settings.
- 12 released rows re-read through the Hugging Face viewer: clean UTF-8; a wrong-channel call in 1 row.
- vLLM's current cache config and the v0.34 and v0.35 notes: hybrid prefix caching now keeps checkpoints at prompt tails; the default v0.35 build needs CUDA 13.2.
- Prices re-read from the GPU cloud's price list and the Qwen API's list of models.
- **An independent stress test of the GPU plan** (one helper, about 33 minutes) returned 12 findings. I verified each before use: 11 are folded in below (the replay gate, one export path, load-independent caps, the stop tokens, the CPU rehearsal, snippet and retrieval checks against their logs, the re-timed boxes, the power statement, the judge protocol, the training gates, the answer-level leakage scan). One is refuted: its "double-encoded data" was its own reader decoding UTF-8 as cp1252 on Windows.

**Context sources:**
- NVIDIA's NeMo Data Designer write-up, and the BrowseComp-Plus cards and indexes.
- DR Tulu 2 (arXiv 2612.02821) and RE-TRAC (arXiv 2602.02486).
- Hugging Face trending models of 1.4B to 5B parameters from 2026, the Qwen org listing, and six candidate configs and templates.
- The Qwen3.5 template and modeling code, and the vLLM Qwen3.5 recipe.

**The local GPU history** was mapped by one helper. Its key points:
- memo-build ran vLLM 0.32.0+cu129 on the R570 driver on an A6000.
- It measured 6,450 tokens/s full-tuning Qwen2.5-1.5B at 4K.
- Spot VMs cannot hibernate.
- The D30 pid/port lessons apply.

### A. What OpenResearcher did (numbers as printed, each checked against the source)

| Stage | Fact |
|---|---|
| Questions | 6K sampled (10%) from MiroVerse-v0.1, answers "normalized". The dataset holds 6,102 question ids |
| Bootstrap | Serper search on question plus answer, about 3 pages scraped per question, cleaned into 10K gold documents; about $42 one-time (Notion B.3) |
| Corpus | 15M FineWeb documents (about 10B tokens) plus the gold documents. The card says 14,878,084 docs, about 11B tokens, ODC-BY; gold documents sit at the lowest docids (docid 0 is the gold page for qid 0) |
| Index | Qwen3-Embedding-8B through Tevatron, last-token pooling, FAISS. About 8 h on 8 A100s to embed, served on 4 H100s |
| Tools | `browser.search(query, topn=10)`; `browser.open(id, cursor, loc, num_lines, view_source, source)`; `browser.find(pattern, cursor)`. Rendered by gpt-oss `SimpleBrowserTool` as cursor pages with numbered lines and `【id†title†domain】` links. Snippets: Lucene UnifiedHighlighter, 180 characters. Untitled FineWeb pages show as "Doc N" |
| Teacher | GPT-OSS-120B (Harmony format, reasoning effort High), 16 seeds per question, at most 128K tokens and 150 turns, temperature 1.0, top-p 0.95, 64 H100s for about 2 days. Dropped: context overflow, malformed calls, no answer. Result: 16 × 6,102 = 97,632 trajectories, MIT, 7.46 GB parquet |
| Trajectory stats (Table 2) | success 56.7%; tool calls 38.4 (success) / 71.7 (fail), medians 24 / 79, max 185; search 22.1 / 48.8, open 13.4 / 19.6, find 2.8 / 3.2. Pass@k for k = 1, 2, 3, 4, 8, 16: 0.567, 0.639, 0.676, 0.699, 0.749, 0.792. About 1,250 questions are never solved in 16 tries |
| Student SFT | NVIDIA-Nemotron-3-Nano-30B-A3B-**Base** (hybrid Mamba-attention MoE, 31.6B total, 3.2B active). Correct-only, about 55K trajectories; Megatron-LM; 8 H100 × about 8 h; packed to 262,144 tokens; 347 steps. Loss on every assistant turn, reasoning included; all reasoning after the question stays in context |
| Eval | BrowseComp-Plus: 830 questions, official 100,195-doc corpus, Qwen3-Embedding-8B FAISS index. Temperature 1.0, top-p 1.0, at most 8,192 new tokens per turn, at most 200 turns. GPT-4.1 judges the final message only; accuracy = correct / 830 |
| Results | BC+ 54.8 (base Nemotron-3-Nano 20.8, so +34.0); BrowseComp 26.3; GAIA 64.1; xbench-DeepSearch 65.0 |
| RQ1 | Correct-only 54.81, incorrect-only 55.06, all 54.46 on BC+ |
| RQ2 | Without gold documents: gold-hit 29.54 → 1.73; trajectory accuracy 56.86 → 43.81; BC+ 54.81 → 6.35 |
| RQ3 | Turn-budget sweep: accuracy and gold-hit plateau past about 100 turns (0.583 / 0.493 at 150) |
| RQ4 | Teacher with search only / + open / + find: accuracy 43.86 / 56.39 / 62.17; gold-hit 1.45 / 51.20 / 53.37; first hit at turn 41.0 / 20.6 / 17.2; calls 70.6 / 53.6 / 50.0; tokens 80.5K / 58.1K / 52.2K |
| RQ5 | P(correct \| search-hit) 61.84; P(correct \| open-hit) 86.72; P(search-hit \| correct) 99.38; P(open-hit \| correct) 95.01. 303 of 830 with no gold page opened score 7.9% |
| Notion C.1 | Teacher on BC+: 56.0 with the BC+ corpus, 0.71 with FineWeb only, 31.2 with FineWeb plus BC+ |

### B. What the code really does (protocol details the paper leaves out)

- **The agent loop** (`deploy_agent.run_one`):
  - The system prompt is the browser description plus "Today's date"; the user turn is the raw question.
  - Each round re-renders the whole chat with the tokenizer's template (`tools=` passed) and calls vLLM `/v1/completions` with 8,192 max tokens.
  - It parses `</think>` and `<tool_call>` (JSON, or XML `<function=…><parameter=…>`), runs one browser call, appends the result, and repeats.
  - It stops on "Exact Answer"+"Confidence" or "answer:". With neither a tool call nor an answer, it keeps looping (Case 7: 71 empty turns).
- **The search service:**
  - Corpus parquet loaded into dicts.
  - BM25 (pyserini/Lucene, Java 21) or exact dense FAISS (Qwen3-Embedding-8B, fp16, about 15 GB of GPU memory, query prefix "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:").
  - `/search` returns title, url and summary. `/get_content` parses `---title/author/date---` front matter.
- **Eval script:** GPT-4.1 grader template, which reads the final message only. It prints both "judged" and "overall" accuracy.
- **Training:**
  - `materialize.py` renders with the template, splits the render into role chunks, and checks that the joined chunks equal the full render.
  - `pack.py` packs to 262,144 tokens with best fit and never puts the same question twice in one pack.
  - The script uses GBS 60, LR 5e-5 cosine to 5e-6, warmup 2,000 samples, weight decay 0.1, clip 1.0, β2 0.98, and 20,872 samples (347 steps).
- **Released data format:** raw Harmony messages.
  - system (identity, date 2026-01-16, effort High, tool schema);
  - developer ("You are a deep research agent…" plus the Explanation / Exact Answer / Confidence format);
  - user "Question: …";
  - assistant `analysis` text;
  - assistant `analysis` calls with recipient `browser.*`;
  - tool results;
  - one `final`.
  - There is no correctness label.

### C. Data profile (300 real trajectories from seeds 42, 47 and 55, streamed in memory)

| What | Value |
|---|---|
| Length | median 134K chars (about 37K tokens at 3.6 chars/token), p90 326K, max 399K. Fits within 32K / 64K / 96K tokens: 46% / 67% / 93% |
| Composition | tool results 83% of characters, analysis text 13%. Supervision is about 15% of tokens |
| Tool calls | median 47, p90 105, max 149; mean search 33.7, open 15.6, find 3.0 |
| Endings | final channel 300 / 300; "Exact Answer:" line 291 / 300 |
| Question noise | gold answers over 80 characters: 120 / 300 (MiroVerse open-ended items); questions naming a missing attached file: 2 / 300. qid 0 holds a WikiTables `.xlsx` note: 332 messages, wrong answer, gold `\boxed{Hawthorn}` |
| Correctness | A cheap normalized match credits 82 / 300. Long answers defeat string matching, so correctness labels need short-answer questions or a judge |

**Their 50 converted, correct-only examples:** about 119K characters, 33 tool calls and 75% tool text on average.

### D. Inconsistencies found (reported in the notebook, never over-read)

1. **Training settings, paper against script:**
   - global batch 64 against 60;
   - "no learning-rate decay" against cosine to 5e-6 with 2,000-sample warmup.
   - The step count, 347, matches both.
2. **Tongyi DeepResearch on BC+:** 51.9 in the teaser against 44.5 in Table 1.
3. **Teacher on BC+:** 62.17 (RQ4) against 56.0 (Notion C.1).
4. **RQ3** is drawn as a smooth fitted curve. It reaches 0.583 at 150 turns, while the headline run reports 54.8.
5. **Retriever:** the paper and code say Qwen3-Embedding-8B dense; NVIDIA's write-up says BM25.
6. **Corpus:** "15M docs ≈ 10B tokens" (v2) against "10 trillion" (v1) against 14,878,084 docs and about 11B tokens (card).
7. **Trajectory count:** "97K+" (paper) against "96K" (cards) against 97,632 (data).
8. **"Maximum context length per turn 8192"** is really max new tokens per turn.
9. **"Normalized concise answers"** against the released answers: 40% are over 80 characters, and some keep `\boxed{}`.
10. **Their own format mismatch:**
    - training data: system = browser text with no answer-format instruction, user = "Question: …";
    - eval: system plus date, user = the raw question.
11. **Appendix (v2)** describes baselines and benchmarks (BrowseComp-ZH, DeepSeek-V4, GPT-OSS) that no results table shows.
12. **Repo hygiene:**
    - the repo has no license file;
    - the README's "browsecomp-plus" commands fail `run_agent.sh` (it expects `browsecomp_plus`);
    - `--reasoning_effort` is unused.
13. **Licensing:** the MiroVerse questions are CC-BY-NC-4.0, while the dataset is labeled MIT. Disclosed; weights stay private (his answer).
14. **Correct-trajectory count, three values:** the main blog's text says 55,824 correct of 97,632; its own table says 55,302 of 97,524; the paper says "about 55K".
15. **Pass-rate breakdown:** the main blog says more than 30% of questions sit near 0% solved and about 20% near 100%; the paper's text and its histogram show about 21% near 0% and about 34% near 100%.
16. **Teacher on BC+, a third value:** the main blog prints 57.0, beside 62.17 (RQ4) and 56.0 (Notion C.1). Item 3 now has three numbers for one model.
17. **Baselines in the main blog against the paper:** Claude-4-Sonnet GAIA 68.3 and xbench 64.6 (blog) against 57.6 and 64.0 (Table 1); the blog lists DeepSeek-V3.1 (685B) where the paper lists DeepSeek-R1; Tongyi 51.9 (blog and teaser) against 44.5 (Table 1).
18. **Wording drift in the main blog:** "15M documents (≈10 trillion tokens)" repeats the v1 typo; "Qwen-3-8B-Embedding" for Qwen3-Embedding-8B; "150 max search steps" where the paper's 150 counts every tool call; "60 tool calls × 6K × 16 = 5.76M requests" uses a round 60 (the measured means are 38.4 and 71.7).
19. **No training curve was released:** the repo's `wandb.png` and `eval.png` are small icons, not plots.
20. **Case-study numbering:** the source file `case10.tex` holds "Case 9" and `xbench.tex` holds "Case 5"; the printed numbering is the one cited.
21. **Malformed calls survived their filter:** the paper says trajectories with malformed calls were dropped, yet about 1 released row in 12 to 16 holds a call written into the wrong channel, never executed, followed by an invented page (row 11 of seed 42, and 3 of the stress test's 47 rows).

### What the case studies teach (all 10 read in full)

| Case | What happened | What we take |
|---|---|---|
| 3, BrowseComp (8 search, 11 open, 4 find) | success after opening and searching inside pages | the open-then-find habit is what SFT should transfer |
| 4, GAIA | the model passed `top_n` and `recency_days`, got `Error: Invalid arguments for function 'search'... unexpected keyword argument 'recency_days'`, then recovered | our renderer returns the same error text, and invalid-argument turns are counted per model |
| 5, xbench (12 search, 9 open, 2 find) | a `site:` query returned `Error during search for ...: No results returned for any query: [...]`, then a reworded query worked | the empty-result string is reproduced exactly |
| 6, BC+ failure | gold page found at turn 12, 90 turns, wrong answer at 92% confidence | stated confidence is not calibrated; we measure it (section 31) |
| 7, degenerate loop | 71 turns with neither a call nor an answer | the reason our episode ends at the first turn without a call |
| 8, BC+ failure (64 search, 0 open, 0 find) | never opened a page, guessed at 55% confidence | "never opened a page" is a failure category of its own |
| 9, xbench failure (12 search, 37 open, 6 find) | the full list was on screen at turn 3, the enumeration stopped at 4 of 8 | "opened the evidence, answered wrong" is a separate category |

**Tool-result layout, as printed in the cases** (the renderer test compares against it byte for byte):
- search: `[n] <query> (web-search://ts=<epoch>)`, then `**viewing lines [0 - 50] of 76**`, then `L0:` to `Ln:` lines with `URL: web-search://ts=...`, `# Search Results` and `* 【id†title†domain】 snippet`;
- open: `[n] <title> (<url>)`, `**viewing lines [a - b] of N**`, numbered lines from the cursor position;
- find: `[n] Find results for text: \`pattern\` in \`title\``, a `/find?pattern=` URL, and `# 【k†match at Lx】` blocks.

### E. Their recipe against ours, choice by choice

| Their choice | Ours | Why | Effect on comparison |
|---|---|---|---|
| GPT-OSS-120B writes 97,632 trajectories over a 15M-doc offline corpus | we train on their released trajectories (seeds 42 and 43), and a Qwen teacher runs the same offline loop on a small corpus (Part I) | 64 H100 for 2 days is out of reach | we test the SFT half on their data; the synthesis half is shown working, not scaled |
| Nemotron-3-Nano-30B-A3B **base**, full SFT, 55K trajectories packed to 262K, 347 steps | Qwen3.5-4B **post-trained**, LoRA r 64, about 600 to 800 trajectories of 32K tokens or fewer, about 75 to 100 updates of 8 | one A6000 for 2 h 15 min | a far smaller dose; a gain is harder to show, a loss is possible |
| loss on every assistant turn, reasoning included | same | | same objective |
| BC+ corpus, Qwen3-Embedding-8B FAISS, top 10 | same model, same Tevatron index, top 10 | | retrieval comparable |
| temperature 1.0, top-p 1.0, 200 turns, 8,192 new tokens a turn | temperature 0.6, top-p 0.95, top-k 20, 100 turns (their RQ3 plateau), 8,192 a turn, 131,072-token context, 64K generated tokens a question | Qwen's precise-task thinking setting, lower noise at small N; GPU time | stated beside every number |
| loop continues with no call and no answer | episode ends at the first turn without a call | avoids Case 7 loops | stated; applies to both our models |
| GPT-4.1 judge on the final message, 830 questions | Qwen3.8-27B judge (Claude Haiku second) on the final message, calibrated against their GPT-4.1 verdicts; the first N (about 100 to 150) of a seeded permutation | budget, Qwen focus | judge agreement printed; N and the detectable gain stated |
| all correct trajectories | correct, short-answer, at most 32K tokens, the answer seen in a page read, wrong-channel rows dropped | a 4B model on one GPU; no guessed answers taught | the funnel is printed |

### F. Small-model landscape, Dec 2026 (why Qwen3.5-4B, and what "good" means)

- **Qwen3.5-4B (Feb 2026, Apache-2.0):**
  - 32 layers: 24 Gated-DeltaNet and 8 full attention, the full ones with 4 KV heads × 256 dims, so about 32 KB of KV cache per token.
  - hidden size 2560, vocabulary 248,320, 262K native context;
  - 4.66B parameters including the vision tower and the MTP layer.
  - Its template keeps every thinking block after the question, matching OpenResearcher's training layout.
  - It uses the same XML tool-call format as their student's template, and Hugging Face has a text-only `Qwen3_5ForCausalLM`.
- **DR Tulu 2 (Ai2, Dec 1 2026):** same Qwen3.5-4B start, RL only, about 100K B300 GPU-hours.
  - Untrained Qwen3.5-4B on BC+: **45.8% with Qwen3-Embedding-8B, 24.9% with BM25**.
  - Their RL policy with Qwen3-Embedding-8B: 63.1%. Final DR-Tulu2-4B: 53.1% (BM25).
- **Bars for our student:**
  - its own measured base in our harness (the real control);
  - 54.8%, OpenResearcher-30B on the same questions;
  - 63.1%, RL at roughly 10,000× our compute.
