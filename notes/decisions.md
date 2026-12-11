# Decisions made after the plan was approved (Dec 9 2026)

Each entry: what was decided, the evidence, and what it changes. Times in UTC.

## D1. vLLM 0.32.0+cu129 on the R570 / CUDA 12.8 image

- **Evidence:**
  - v0.35.0 and v0.34.0 ship no CUDA 12.9 wheel, neither as a GitHub release asset nor on wheels.vllm.ai (0.35.0/cu129, cu128 and cu130 return 404; 0.34.0 has only cu130). v0.35.0's default build moved to CUDA 13.2.1 (release notes).
  - The newest image list of the GPU cloud has only R570 / CUDA 12.8 images, in every region, the A6000 stock included. An R595 / CUDA 13.2 image appeared only in the Oct 25 list.
  - vLLM 0.32.0 already has `prefix_cache_retention_interval` with default 0: "retains only semantic checkpoints, including the latest replay boundary and shared-prefix junctions", and `mamba_cache_mode` "align" is the default with prefix caching. That is the memory-light behaviour append-only prompts need. The stress test's worry (dense snapshots every block) applies to `None`, not to the default.
  - memo-build ran 0.32.0+cu129 on this driver on an A6000 (Nov 28).
- **Changes:** the serving venv pins `vllm==0.32.0+cu129` from the release asset. The replay gate on 16 logged trajectories is the live check; no second version is tried inside the session.

## D2. The grader text is OpenAI simple-evals' BrowseComp template (MIT)

- **Evidence:** `GRADER_TEMPLATE` in `simple-evals/browsecomp_eval.py` and in OpenResearcher's `eval.py` are identical after `.strip()`: 1,290 characters, sha256 prefix `0f0023ee579b8c13`. Compared by parsing both files with `ast`, never executing them.
- **Changes:** `qrkit/judge.py` carries the simple-evals text with its MIT notice. Their unlicensed repo is only read.

## D3. Laptop environment

- `.venv` (Python 3.12.14 from uv): torch 2.15.0+cpu, transformers 5.27.0, pyarrow 26.0.1, pandas 3.1.2, huggingface_hub 2.6.0, gpt-oss, bm25s, scikit-learn, anthropic, httpx, matplotlib, nbformat, nbclient, ipykernel, pytest, pyflakes. All inside the project (`UV_CACHE_DIR=.uv-cache`).

## D4. The stress test's "double-encoded data" finding is refuted

- **Evidence:** rows 0 to 11 of seed 42, read through the Hugging Face viewer API, hold proper `【` link markers (1,089 in row 0), no `ã€` sequences and no lone surrogates; the gold answer reads `\boxed{Hawthorn}`. The pattern the helper reported (`【` as `ã€` plus `\udc90`) is exactly UTF-8 bytes decoded as cp1252 with surrogate escapes, the Windows default.
- **Changes:** every file is opened with `encoding="utf-8"`, and a test asserts that converted text holds no `ã€`, `â€` or lone surrogates.

## D5. Wrong-channel rows are real and are dropped

- **Evidence:** seed 42 row 11 holds 2 messages with `channel browser.open` and `recipient assistant<|channel|>analysis` (1 of 12 rows read; the stress test saw 3 of 47).
- **Changes:** filter 1 drops any trajectory with a channel or recipient outside the expected set; the count is printed in the funnel.

## D6. Tool-error filter: at most 5 errors, not 2

- **Evidence:** across all 12,204 released trajectories, tool errors are routine (median 4, p90 27), and almost all are environment noise: a guessed URL not in the corpus (`Error fetching URL ...: Search error 404: {"detail":"URL not found in corpus: ..."}`), an empty search error, or the renderer refusing control characters ("All strings must be XML compatible"). Inside the pool that is already correct, short-answer, well-formed and at most 32K tokens, errors are rare (median 0, p75 2, p90 5). "At most 2" keeps 974 questions; "at most 5" keeps 1,087.
- **Changes:** filter 6 is "at most 5 tool errors" (the p90 of the eligible pool), set from the training data only, before any BC+ score exists.

## D7. The 32K cap stays; correct trajectories are short by nature

- **Evidence:** the correct, short-answer, well-formed pool has a median of 16 calls even with no length cap (48 across all rows). Caps of 24K, 32K, 40K, 48K and 64K tokens give median calls 12, 14, 14, 15, 15 and p90 calls 22, 27, 31, 33, 38. Correct teacher runs are short (their Table 2: medians 24 and 79 calls for successes and failures), so depth comes from correctness, not from the cap. Their RQ1 found correct-only, incorrect-only and all trajectories train equally good students (54.81, 55.06, 54.46).
- **Changes:** none to the recipe. The notebook reports the gap between the training pool's depth (about 14 calls) and the released data's (48) as a finding, beside RQ1.

## D8. BrowseComp-Plus decryption

- The canary is read at run time from the downloaded dataset card, so it never sits in our code or outputs. Decrypted rows go to `runs/bcplus/decrypted.jsonl`. The per-question means (2.90 gold, 6.10 evidence, 76.28 negative pages) equal the card's.
- The sealed evaluation order is `random.Random(20261209).shuffle` over the 830 ids sorted as integers.

## D9. No question-level contamination

- 6,102 training questions against 830 BC+ questions: 0 shared 13-grams; TF-IDF (unigrams and bigrams, English stop words) maximum cosine 0.240, median 0.044, so nothing reaches the 0.6 flag and nothing needed reading by hand.

## D10. Twenty results per search, as their tool did (the plan said top 10)

- **Evidence:** gpt-oss's `SimpleBrowserTool.search(query, topn=10, top_n=10, source=None)` deletes `topn` and always asks the backend for `max_search_results` (default 20). OpenResearcher's service then returns that many documents, and the page shows the first 1,024 o200k tokens of them. The teacher's pages were built this way.
- **Changes:** our backend serves 20 documents per search through the same tool, so the student sees the pages the teacher saw.

## D11. The environment, rebuilt from reading their service (nothing copied)

- **Search:** dense retrieval over the BC+ corpus (Qwen3-Embedding-8B, end-of-sequence pooling, normalized, fp16, the instruction prefix, flat inner-product FAISS over the four Tevatron shards), then for each document: its front-matter title or "Doc <docid>", and a snippet.
- **Snippet:** Lucene's UnifiedHighlighter over the page body with every matching passage (up to 50) joined by " … ", cut to 180 characters; an exception or no match gives the first 180 characters. We use a Python version, measured against their logged snippets before any GPU time (D12).
- **Pages:** gpt-oss's own `process_html` renders the search page (HTML list items, HTML-escaped, the page URL `web-search://ts=<n>`) and opened pages (the body as HTML), so layout, wrapping and the "XML compatible" failures match. Our `ts` counter is deterministic, so episodes replay exactly.
- **Front matter:** the first `---`/`title:`/`---` block found anywhere in the text gives the title, and the body stops at the next `---`. Pages with a horizontal rule are cut there in their service too, so the quirk is kept.
- **Errors (byte-equal to the training data):** `Error fetching URL \`u\`: Search error 404: {"detail":"URL not found in corpus: u"}`; `Error: Invalid arguments for function 'search'. Please check the function signature. Details: SimpleBrowserTool.search() got an unexpected keyword argument 'recency_days'`; gpt-oss's own `Invalid link id`, location and find errors.
- **Logging:** gpt-oss logs a traceback for every 404 through structlog; only errors are logged now.

## D12. Snippets: a Python port of their Lucene path, 96.7% identical on 20,043 logged results

- **What their service did (read, not copied):** the classic QueryParser over a `StandardAnalyzer` (no stopwords, no stemming) builds the query; a `UnifiedHighlighter` built without a searcher (formatter tags `""`, ellipsis `" … "`) highlights the page with at most 50 passages; the service strips the result and keeps 180 characters; a parse error gives the unstripped first 180 characters.
- **The port (`qrkit/browser/lucene.py`):** the QueryParser grammar (a trailing `?` makes a wildcard, so "France?" stops matching "France"; `+`, `-`, AND and NOT decide whether a page matches at all; fields other than `content` never match); Unicode word tokens; Java's sentence iterator; passages grown from each match to its sentence; Lucene's passage score in float32 with every term weighted alike (weight matches report frequency 1); the best 50 kept in page order; " … " only between passages that are not adjacent.
- **Java's sentence rules** come from OpenJDK's `SentenceBreakRules` (read through a fetch, rules reimplemented): a newline is whitespace; after a period a sentence ends only before a capital letter (after spaces) or before a run of opening punctuation or symbols that ends in a letter; `!` and `?` always end one. Java's `preceding()` with an empty cache first scans backward to a "safe point" (a period or terminator followed by a symbol, or a terminator followed by a lower-case letter or digit), so a page's first passage can start at such a period; Lucene asks with an empty cache only for that first passage.
- **Measured on 1,591 logged pages (3,000 searches drawn with seed 0 from 33,148; a page is kept when every result resolves to one document by title and domain), 20,043 results, snippet lines compared byte for byte after the real browser renders both:**

  | Version | Identical results |
  |---|---|
  | first version (every matching sentence, " … " everywhere) | 70.6% |
  | the port, my guessed sentence rules | 95.6% |
  | guessed rules, a newline ends a sentence | 43.8% |
  | guessed rules, a digit may start a sentence | 92.4% |
  | guessed rules, any period then a space ends a sentence | 90.6% |
  | the port, OpenJDK's rules | 96.1% |
  | **OpenJDK's rules and the first-passage safe point (used)** | **96.7%** |
  | the same, terms weighted by their count in the page | 94.5% |

- **A bug of mine the measurement exposed:** a long title wraps inside its `【id†title†domain】` marker, and the first page parser read results line by line, so a wrapped result was glued onto the one before it and dropped from the rebuilt page. That alone held the first measurement at 51.8%. `page_items` now joins the wrapped lines and splits on the markers.
- **Changes:** the backend uses the port; `snippet_v1` stays only to reproduce the comparison. Java stays off the VM (the plan's fallback was pyserini on the VM if the port failed).
- **Residual:** 3.3% of results differ, mostly in which later passage follows a " … ". The first passage, which the model reads first, matches in nearly all of them. Both models see the same pages, so the paired test is unaffected; the gap to the training data's snippets is disclosed.

## D13. The BrowseComp-Plus answer scan matches whole words

- **Evidence:** the scan tested `answer in text` on joined words, so an answer could match inside longer words (an answer like "son of god" sits inside "jackson of godfrey"). Of 219 trajectories it removed, 36 were such false hits. The other 183 hold one of 35 BC+ answers as whole words; the most frequent of them appears in 624 of all 10,580 trajectories, so these are mostly common entities, not leaked questions.
- **Changes:** answers must match whole words. Every real hit still excludes the trajectory, as the plan says, so common-entity trajectories stay out at a cost of about 150 rows; the question-level check (D9) found no question overlap.
- **Effect:** eligible rows 1,350 to 1,385 and questions 817 to 834; the training order is now 800 trajectories, 12,552,130 tokens (14.0% supervised), and the held-out set 30 trajectories, 440,680 tokens.

## D14. Missing answers read back from parquet are NaN, not None

- **Evidence:** pandas 3 reads a missing string as NaN, so `exact_answer is not None` passed 311 trajectories with no Exact Answer line. They were dropped one step later by the answer rule, which rejects non-strings, so the selection was unchanged (selection file and both training arrays content-identical, checked by sha256 and an array digest) but the printed funnel put them at the wrong step.
- **Changes:** anything that is not a string counts as missing, both where the stats enter and in the filter; the funnel now drops the 311 rows at "has an Exact Answer line".

## D15. The VM's two environments are pinned at their key packages, then frozen at install

- **Evidence:** pre-locking both environments on the laptop would mean downloading the 400 MB vLLM wheel here just to read its metadata (GitHub release assets carry no separate metadata), and he asked for heavy work to stay off the laptop. memo-build installed the same wheel on the same image without trouble.
- **Changes:** `vm/setup.sh` pins what matters (vLLM 0.32.0+cu129, gpt-oss 0.0.9, transformers 5.27.0, the version every local test ran on, and the same PyTorch in both environments), installs flash-linear-attention before transformers so a version bound there cannot pull transformers back, and writes the resolved versions to `logs/freeze_serve.txt` and `logs/freeze_train.txt`. A broken fla import is reported at setup; the training gate stops a run without the kernel.

## D16. Evaluation concurrency: ten in flight, launches held to 70% of the KV pool, vLLM at 0.60

- **Arithmetic:** the 8 full-attention layers hold 32 KB of KV per token. At 0.55 of the card vLLM keeps about 15 GiB for KV and recurrent state, about 480K tokens. Sixteen episodes growing toward 131K tokens each would need several times that, so the server would preempt constantly; and decode is bound by reading weights plus every running sequence's KV, so throughput barely rises past about 8 to 10 long sequences (16 at 60K tokens: about 307 tokens/s; 8: about 258).
- **Changes:** at most 10 questions in flight (`config.MAX_IN_FLIGHT`); a new question launches only while the running contexts fill under 70% of the pool, read from vLLM's own "KV cache size" line (the plan's rule, now in code); vLLM gets 0.60 of the card, since the fp16 embedder needs about 15 GiB beside it. The replay gate runs 4 logged trajectories at once, a load the pool can hold, so it tests prefix caching, not overload.

## D17. The GPU work runs in phases with hibernation between them, with a dev split for trial and error

- **His steer (Dec 9):** "the goal is to achieve good results for that we need to do trial and error", heavy work on the VM, the pipeline at full depth.
- **Changes:**
  - The A6000 runs in phases and hibernates between them (on-demand; a spot VM cannot hibernate), so results are read and code fixed on the laptop without paying for an idle GPU; `qrkit/gpu.py` counts running hours against the 8.0 h cap, and the watchdog pulls results and deletes the VM near it.
  - Recipe choices are tried on a **dev split of 60 BC+ questions** (the last 60 of the sealed permutation), never on the test questions (the permutation from its start); 3 more questions only smoke-test the harness (`bcplus.splits()`).
  - The training run saves adapters at fractions of its schedule as candidates, so the amount of training is one of the choices tried on dev.
  - Phase A (setup, gates, smoke, the base model on dev) measures the real speeds; what fits in the remaining hours, and whether more trial and error is worth more hours, is reported to him then.

## D18. A spot A6000 as one continuous session, no hibernation (his call, Dec 9)

- **His words:** "dont we just create a6000 spot VM?", then "yeah carry on".
- **Why:** hibernate and restore were never exercised in our toolchain (memo-build's three VMs were all spot and deleted), the provider's pages disagree on whether the public IP survives an API hibernate, and a restore needs a free card. A spot A6000 is the path memo-build ran three times, at $0.40 an hour against $0.50.
- **What changes:** D17's hibernation between phases is dropped. The phases run back to back on the same VM; the watchdog pulls results and deletes the VM at 7.75 running hours (the 8.0 h cap less a 15-minute margin). A failed step pulls the logs and leaves the VM up for inspection, and my reading time between phases counts against the cap. A reclaimed spot VM costs a fresh setup (about 30 minutes), not results, because each phase is pulled when it ends and training saves its adapter every 30 minutes.
- **Code:** `qrkit/gpu.py` takes spot first and on demand only when no spot card is in stock; `gpu_ctl.py up --on-demand` refuses spot; Phase A ends after its pull.
- **Fixed before launch:** `qrkit/browser/dense.py` now expands `~` in the index pattern (the retrieval check passed it unexpanded through a shell quote and would have found no shards); `vm/setup.sh` gives each download three tries and fails setup unless every download log ends in `exit 0` (under `set -e` a failed download's subshell died before writing its code); `scripts/stage1.py` keeps polling through a slow SSH round trip.
- **At launch (Dec 9):** for a few minutes no A6000 was in stock in any region (A100 80GB spot at $1.08 and H100 80GB spot at $2.00 were); one A6000 spot came free and Phase A started on it. Account credit at launch: $137.31.

## D19. The export's parity check tested a model nobody serves; it now checks the checkpoint reloaded from disk

- **Seen (Dec 9, Phase A):** `vm/export.py base` failed its own check: the exported text model's log-probabilities differed from the original vision-language model's by a mean of 0.108 and at most 2.51 over 2,046 positions (tolerances 0.001 and 0.05).
- **Diagnosis** (`vm/diag_export.py`, `vm/diag_export2.py`): not the weights. The original stores 48 tensors (each Gated DeltaNet layer's `A_log` and norm) in fp32, but `from_pretrained` loads them in bf16 too, and keeping every state-dict dtype changed nothing. The wrapper passes only token embeddings to the text model, and the text model called directly matches it exactly. The difference was `Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)`: `.to()` also cast the non-persistent rotary `inv_freq` buffer to bf16, which `from_pretrained` keeps in fp32, and that buffer is never saved.
- **Fix:** the export is saved first, reloaded with `from_pretrained`, and that reloaded model is compared: mean 0.0, max 0.0. Training and merging load through `from_pretrained` and were never affected. Both exports store every weight in bf16, as the original runs in memory, so base and trained stay symmetric.
- **Also fixed:** the phase script crashed on printing a remote log tail that held a progress bar (`█`), because Windows writes a redirected stdout as cp1252. `stage1.py`, `gpu_ctl.py` and `gpu_watchdog.py` now reconfigure stdout to UTF-8, and Phase A was relaunched from the step after the export.

## D20. The parity gate measures vLLM against an fp32 reference, relative to transformers' own bf16 drift

- **Seen (Dec 9, Phase A):** vLLM serving the base export differed from transformers by a mean of 0.122 per token (max 1.94) on the two parity prompts, against the plan's tolerance of 0.02 (set from memo-build's pure-attention model).
- **Measured** (`vm/diag_hf_torch.py`, `vm/diag_fp32.py`, outputs in `runs/checks/`): every pair of bf16 implementations disagreed by about as much (transformers with fla against without fla 0.126, transformers against vLLM serving the original vision-language checkpoint 0.123, without fla 0.134), and the gap grows with position (0.007 over the first 16 tokens, 0.16 past 512). Against transformers in fp32: fla in fp32 0.010 (so the fla binding is right), vLLM in bf16 0.081, transformers with fla in bf16 0.095, without fla 0.106. Mean log-probability: fp32 -3.1985, vLLM -3.2000, transformers -3.2050. So about 0.1 per token is bf16 drift in Gated DeltaNet's recurrent state, in every implementation, and vLLM is the closest to fp32 of the three.
- **New rule:** `checks.py reference` writes transformers' log-probabilities in bf16 and in fp32; `checks.py parity` passes when vLLM's mean distance from fp32 is at most 1.25 times transformers' own bf16 distance, its largest at most 1.5 times, and its mean log-probability within 0.02 of fp32's. A broken export or loader adds error on top of the floor (the bf16 inv_freq bug of D19 was a separate, exact-zero check).
- **Merge check:** `export.py merge` now merges and compares in fp32 (merged against unmerged adapter, mean at most 0.02, max at most 0.3) and also records how far the adapter moved the model from the base; the merged model is saved in bf16 like the base.
- **Also learned:** vLLM serves the text-only export and the original vision-language checkpoint alike (0.122 and 0.123 from transformers), so the one export path stays.

## D21. Amendment 1: launch for 80 minutes, then let every question finish; tighter token limits; 8 in flight

- **His words (Dec 10):** "carry on now think hard ... VM etc no work for more GPU hours ok take budget around 3 dollar". Read as: no hours beyond the 8 (so no second recipe), and about $3 in total for the VM ($0.41 spent on Dec 9).
- **Evidence** (Dec 9 server log and the five finished base questions): ten long contexts filled the KV pool from 25% to 91% while decoding fell from about 250 to 128 tokens per second; one runaway turn's four tries of 8,192 tokens were 35% of all tokens generated; ordinary turns are short (median 144, 99th percentile 1,472). `tools/sim_eval.py` replays those episodes on a step-time model fitted to the server's log (24 ms plus 9.11e-5 ms per live token): the sealed settings would launch about 27 test questions with the pool over full.
- **Considered and rejected:** moving the 8B query embedder to the CPU (about 30% more questions, but 32 GB of the VM's 58 GB RAM in fp32, and a kill mid-test would cost more); an A100 (about the same cost per question at $1.08 an hour); keeping the box rule (it scores a slow question wrong for a scheduling reason).
- **Changes, sealed as `notes/hypotheses_amendment1.md` (sha256 `0d0c07dd...`, 02:54:45 UTC Dec 10) before any test question ran:** 8 in flight; 4,096 new tokens per turn, one resample, 32,768 generated per question; an 80-minute launch window for the base model with N = launched and no deadline on any launched question; the trained model on the same N; training box min(135, 60 x (7.3 - h) - 125) minutes; the dev run is not rerun.
- **Code:** `vm/eval_run.py --launch-min` records each launch (`launched.jsonl`) and the window start, so a crash cannot change N, and a rerun finishes launched questions first (`tests/test_eval_window.py` runs the script against a fake server). `qrkit/config.py` holds the new limits.
- **Unattended-run safety:** `gpu_ctl.py up --spot-only --wait-min` waits for a card and never retries while the provider lists one of our VMs; `stage1.py` pulls results and the latest adapter home every 20 to 30 minutes during long steps (`runs/vm/keep/`), and after three minutes without SSH asks the provider whether the VM still exists. `stage1.py` phase `g` is a fresh VM up to the gates, without smoke and dev.

## D22. The base test run thrashed the KV pool; load control added and the run restarted (amendment 2)

- **Seen (Dec 10, 03:20 to 03:31 UTC):** eleven minutes into the base test run, the eight running contexts together outgrew the 640,967-token pool. vLLM reported 5 running and 3 waiting, the prefix-cache hit rate falling, prompt throughput at 7,000 to 15,000 tokens a second and generation at about 14 (it had been about 140), with zero preemptions: each turn's context had been evicted between turns and was read back in, evicting another's. 10 questions launched, 2 finished.
- **Cause:** amendment 1 gates launches at 90% of the pool by the contexts at that moment. Contexts only grow, and nothing limited the ones already running. `tools/sim_eval.py` replayed the five episodes of the first night, which are shorter than these.
- **Considered:** leaving it (it cannot recover while eight long questions run); moving the 8B query embedder to the CPU for a pool of about 1.1M tokens (decode speed is bound by reading the live contexts, so it would barely be faster, and it changes the retrieval numerics after the gate passed); fewer questions in flight (wastes the pool early, when contexts are short).
- **Changes:** `vm/eval_run.py` `Residency`: questions keep launch order, each sends its next turn only if its context fits beside the older ones that fit in 80% of the pool (6,000 tokens of headroom each), the youngest wait between turns, the oldest always runs. Waiting is left out of the 60-minute safety clock (`run_episode(clock=...)`). Sealed as `notes/hypotheses_amendment2.md` (sha256 `685353e2...`, 03:31:38 UTC) before the restart; nobody had read an answer or a verdict.
- **Restart:** the 2 finished questions keep their results, the 8 unfinished ones start again, the 80-minute launch window starts again, N counts all launched. The first attempt's files are kept as `runs/eval/base_test_attempt1`.
- **Tests:** `tests/test_residency.py` (priority order, the oldest always runs, growing contexts never overflow and all finish, the safety clock leaves out waiting).
- **Correction to amendment 2's text:** it names a pool of 640,967 tokens, which was the server of the first night. The server of the test run reports 608,585. The rule itself reads the pool from the running server's own log line, so it is unaffected.

## D23. The VM drives the long run itself; a 60-minute window and a fixed 100-minute training box (amendment 3)

- **What happened (Dec 10, about 04:00 UTC):** he had to switch the laptop off while the restarted base run was going. The laptop drove every step, the spot VM could not be paused, SSH did not answer (probably a changed address, since the VM's firewall lets in only the laptop's address at creation) and results came home only every 20 minutes, so nothing of that attempt was saved. He deleted the VM in the console. Its hours were worked back from the provider's credit: 1.31 h. In all 2.30 h and $0.94 so far.
- **Changes:**
  - `vm/chain.py` runs every step after the gates on the VM (the base test, training, the merge, its checks, the trained test), keeps its own record and stops at the first failed step. The laptop can go off in between.
  - `scripts/run_vm.py watch` copies every changed result and log home every 5 minutes, opens the SSH rule for a new address when the laptop's changes (`gpu.Cloud.allow_me`), fetches the final adapter once, and deletes the VM only after checking that the copy is complete. Only the laptop holds the provider's key, so only it can delete the VM: the end of the run needs it on.
  - `vm/train_lora.py --smoke` and a trial merge run before the base test, because neither had run on this card and both are needed hours into the run.
  - The replay gate is not repeated: it passed on both earlier VMs with these pinned versions, and the test run's own counters show the same thing.
- **The card:** no spot A6000 was in stock on Dec 10 at 07:51 UTC, two on demand were. On demand at $0.50 an hour (D18's fallback), which also cannot be reclaimed and can be paused.
- **Window and box:** `tools/sim_window.py` (the seven finished base episodes, the Dec 9 step time, the rules of amendments 1 and 2): 60 minutes of launches give about 50 questions and end after about 73 minutes. Ten or twelve in flight instead of eight change N by at most four for two to six more minutes, so eight stays. With 100 minutes of training the session ends between about 6.4 and 7.0 running hours, $3.0 to $3.3 in all.
- **Tests:** `tests/test_chain.py` (order, failure, restart, time limits, a server ready only under its own name, the plan against the protocol, the copy's check before a delete).
- **Sealed:** `notes/hypotheses_amendment3.md`, sha256 `5947db1c...`, 08:18:11 UTC Dec 10.

## D24. The training check on the real card found two things no laptop test could

- **Downloaded kernels:** the first training check stopped at its own gate: fla's Gated DeltaNet kernel was never called. transformers 5.27 turns Hub kernels on by default when the `kernels` package is installed (`use_kernels=None` becomes true), and entering train mode swapped the pinned fla 0.6.1 for a copy it downloaded (`kernels-community/fla`, `mamba-ssm`). The loss was right either way, but the code that ran was not the version every check had used, and the gate could not count it. `vm/train_lora.py` now sets `USE_HUB_KERNELS=NO`; the gate then counts 48 calls for the first trajectory (24 layers, once forward and once when checkpointing recomputes them).
- **Data loading:** the script looked up `z["ids"]` once per trajectory, and every lookup in an npz file unpacks the whole array. That cost about 150 seconds of the training box. Now the arrays are read once (identical, checked), in 0.4 s.
- **Measured on the four longest trajectories (about 32,500 tokens each):** 22.2 s each, 1,460 tokens per second, peak 26.2 GiB, 248 of 248 LoRA B matrices with a gradient, 129,859,584 trainable parameters, as `qrkit/student.py` predicts. The first trajectory took 114 s because the kernels compile once.
- **What it would have cost:** without the check, the run would have stopped at the training gate after the base test, with the VM idle until someone looked.

## D25. The load control at 80% still thrashed; lowered to 55% inside the running test (amendment 4)

- **Seen (Dec 10, 08:42 to 08:58 UTC):** sixteen minutes into the restarted base run the prefix-cache hit rate fell from 95% (a running total) toward 80%, with 7,000 to 14,000 prompt tokens a second and 10 to 60 generated. Over 40 seconds at 08:55: 298,000 prompt tokens asked for, 43% found, 37 tokens a second, with only five conversations allowed in and 59% of the pool in use.
- **Cause:** the pool is 1,184 blocks, shared by attention blocks (528 tokens each) and copies of the recurrent state (3 blocks per copy). Reading one 100,000-token conversation back in takes about 190 attention blocks and a state copy for every chunk on the way. With 80% reserved, that does not fit in what is left, so the server drops blocks of a conversation that is only waiting for its page. Blocks are freed from the end of a conversation first, and the end holds the one state copy its next turn needs. Without that copy the whole conversation is read again, which pushes out the next one. The eight questions left from the first attempt were the long ones (seven of them ended by filling their context or their token allowance), so they all grew past 80,000 tokens together.
- **Considered:** the query embedder on the CPU (measured: 4.5 s per query in bf16 on this machine, which has no bf16 instructions; fp32 would need 32 of 56 GB); a restart (throws away about as much work as it saves); a debugger call into the process (worked on a dummy, failed in the real process without harm, not tried again).
- **Change:** `vm/poke.py` overwrites two numbers in the running process's memory without running code in it: the limit (486,868 to 334,721 tokens) and the end of the launch window (60 to 80 minutes). Tested on a dummy with the same objects, written only because exactly one object of the right type held each value. Applied at 09:05:42 UTC, after sealing (sha256 `38a22918...`, 09:01:01 UTC). Record: `runs/eval/base_test/changed_in_run.json`. The training box (90 minutes) was changed the same way in `vm/chain.py`'s plan, and `qrkit/config.py` on the VM now gives the trained test the same 55%.
- **A label put right:** question 87 is recorded as "server error". Its first try of a turn used up the last of its 32,768 tokens, and the second try asked the server for zero. `agent.settled_end` reads such a record as the token cap. It is unanswered either way. `run_episode` now checks between tries. The VM keeps the old code, so both models run the same.

## D26. The base model gets stuck, and the measure for it was fixed before the training (amendment 5)

- **Seen (Dec 10, 09:22 UTC, 17 finished base questions, counts only):** on 9 of them the base model repeats one search, or nearly one, until a limit ends the question. The last turns have the same number of tokens each (185, 185, 185), the longest run of searches without a new page is 84, and none of the 6 answered questions has a run above 5. Two runs add a word to the query each time (795, 796, 797 tokens), so counting exact repeats would miss them.
- **The measure:** a search brings nothing new when earlier searches on the question already returned every document it returns. Stuck = at least 10 such searches in a row. `agent.stale_searches`, on the document ids in the records. Any limit from 6 to 22 marks the same nine questions.
- **Sealed as exploratory:** `notes/hypotheses_amendment5.md`, sha256 `baa4589e...`, 09:23:38 UTC, before the training run started. E1: the trained model is stuck on fewer questions (one-sided exact McNemar).
- **For comparison (`scripts/stale_searches.py`, `runs/data/stale_searches.json`):** the teacher's 800 lessons are never stuck (4,458 searches, 8.8% bring nothing new, longest run 4), and OpenResearcher-30B is stuck on 4 of its 830 questions (longest run 17).
- **It also explains the memory trouble of D22 and D25:** a stuck question grows to the context limit, and eight of those at once overflow the server.
- **The end label "empty turns"** is sometimes the context limit in disguise: with 200 tokens of context left, every try is cut short and counts as empty. The notebook's endings by kind do not depend on the difference.

## D27. A control for our own sampling setting, run last and only if time is left (amendment 6)

- **Why:** the base model is stuck on 17 of its first 28 finished questions and answers 7. DR Tulu 2 reports 45.8% for the same untrained model on the whole benchmark, with the same search model and the same 10 results of 180 characters (facts log). It does not state its sampling or its limits. We sealed the cooler of the two settings on Qwen's model card. If the warmer one (temperature 1.0, presence penalty 1.5) removes the repeats alone, the training mostly repairs something a setting could have repaired, and the notebook must say so.
- **What it is:** the untrained model, the same questions in the same order, those two numbers changed and nothing else (`vm/eval_general.py` changes `config.SAMPLING` and calls `eval_run.main`). Compared on the longest unbroken row of questions from the start of the order that all ended in time, so a question is never left out for being long. Exploratory.
- **What it costs:** it starts after the trained test, needs at least 30 minutes before 7.2 running hours and is stopped there. The session then ends near $3.4, inside the $3.2 to $3.5 he was told.
- **How:** `vm/control.py` waits on the VM for the main chain's record to say done. It only reads that record and keeps its own (`runs/chain/control.json`). The main run's code on the VM is untouched (two new files pushed). `scripts/run_vm.py watch` now keeps the VM while the control waits or runs. The old watcher was stopped first, because it would have deleted the VM when the main chain ended.
- **Sealed:** `notes/hypotheses_amendment6.md`, sha256 `d8c2d6f0...`, 09:56:27 UTC, before the training started. Tests: `tests/test_control.py`.
- **What it cannot show:** the trained model is not run with the other setting.
- **Correction to amendment 6's text:** it says that DR Tulu 2 shows "the same 10 results of 180 characters". The length is the same. The number is not: our browser returns 20 results per search, as OpenResearcher's code does, and theirs returns 10. The control itself is unaffected, and the notebook only says that the previews have the same length.

## D28. The hosted teacher could not open a page by its number; fixed and run again

- **Seen (Dec 10, after grading the first 20 trajectories):** Qwen3.8-Flash-Next opened 171 pages and 148 of the openings failed. All 49 that named a page by number failed with "URL not found in corpus", while GPT-OSS-120B's numbered openings on the same questions fail 3 times in 229.
- **Cause (ours):** the tool schema lets `id` be a number or a web address. The hosted model sends the number as text ("3"), and `run_chat_episode` passed it on unchanged, so the browser took it for an address. The student's loop has converted such values from the start (`agent.coerce`), so the test runs are not affected. The offline test of the teacher's loop used numbers.
- **Fix:** the same `coerce` in the teacher's loop, with a test that sends text. The request history sent back to the API keeps the model's own words, so every turn before the first numbered opening replays from the cache for free.
- **Run again** (`runs/teacher/run2/`); the first run stays in `runs/teacher/` as the record. It solved 8 of 20 without being able to follow a link by number (GPT-OSS-120B: 9 of 20 on each of its two tries).
- **After the fix:** 10 of 20 by both judges, 624 requests (124.8 credits at list price, 49.4 of them new). 34 of 50 numbered openings work. The other 16 bring "Invalid link id", 15 of them because the model used the number in an untitled page's name (Doc 5257) instead of the link's number. 57 of 62 openings by address still fail. Over GPT-OSS-120B's 37 readable trajectories on these questions, 216 of 228 numbered openings work and 3 of 168 by address.
- **Credits:** the first run cost 141.2 and its grading 12.0, so 46.8 were left of the stage's 200. 40 credits moved from the judging stage (90 to 50, about 21 needed) to the teacher stage (200 to 240). The sum of the stage limits stays 410 and the cap 550.
- **Also seen:** 91 of 102 openings by web address failed as well. The teacher asks for pages it remembers from the real web (58 of the 91 on Wikipedia), and this library does not hold them. GPT-OSS-120B does the same (164 of its 167 such openings fail). That is a habit of the models and stays.

## D29. How a loop closes (exploratory)

- **Measured on the base test's token records (Dec 10, 10:20 UTC, before the trained model existed):** a turn copies the turn before it word for word (thought and call) in 39 of 1,437 cases, 2.7%. After one copy the next turn is a copy in 26 of 39, after two in 23 of 26, after eight or more in 659 of 660. Fifteen of the 34 questions hold a run of at least 27 copies.
- **In the 800 lessons:** 0 of 10,990 turns copy the turn before.
- **Reading:** each copy in the context makes the next one more likely. What a lesson can change is how often a loop begins, and what the model does after the first copy.
- **Where:** section 30, after the stuck questions. No prediction was made for it. The same count for the trained model is printed beside it.
- **The final count (notebook, section 30):** base 39 of 1,437 turns copy the turn before, then 26 of 39 after one copy and 691 of 692 after six or more. Trained 15 of 2,393, then 6 of 15 and 48 of 49. The 480 lessons the student saw 0 of 6,641 (all 800: 0 of 10,990). An earlier version of the cell also counted the empty turn our code opens before a limit ends a question; the cold review found it.

## D30. A last answer for every question that ran out, for both models (amendment 7)

- **Why:** the base model ended 26 of 34 questions without an answer, and 7 of the trained model's first 9 ended that way too (Dec 10, 11:50 UTC, counts only). Counted as wrong, they make H1 a comparison of who stops in time. What each model had found out stays invisible.
- **What:** `vm/final_answers.py` takes each such conversation from its record, token for token, and lets the same model write one last turn that is begun for it ("I have no calls left, so I answer now with what I have read.", the end of the thinking, "Explanation:"). At most 2,048 tokens, the sealed sampling. Whole turns are removed from the end of a conversation that leaves no room (at most 3 for the base model). Checked on all 26 base records and the first trained ones before it was sealed.
- **Order:** right after the trained test, while the trained model is served, then the base model is served again. The sampling control of amendment 6 comes after it and keeps its 30-minute rule. The trained test is slower than hoped, so the control may not run.
- **Sealed:** `notes/hypotheses_amendment7.md`, sha256 `486fb8d6...`, 11:53:05 UTC. Exploratory, no prediction. Judged in one batch with the test's answers.

## D31. Why the gold pages stay closed: the list of results, shown to a larger Qwen model (exploratory)

- **Seen (Dec 10, after grading):** a gold page (one that holds the answer) was on a results screen for 24 of the 34 questions in both runs. The base model opened one on 6 questions, the trained model on 11, OpenResearcher-30B on 20 of its 29. Whoever opens one is usually right (5 of 6, 8 of 11, 19 of 20). So most questions are lost at the list of results.
- **Counted by what was visible:** a search returns 20 pages and the first screen shows 11 to 17 of them. The 30B model's log is counted from its rendered pages, so ours is too.
- **The question:** could a reader have known from that screen which result to open?
- **The rule, fixed before any request:** for each model and question, the first search whose first screen showed a gold page (24 moments per model). Qwen3.8-27B, thinking on, temperature 0, gets the question and the screen as the model saw it, and names one link or none. One request per moment, no second try. Compared with what the model itself did next. Reported: gold page, other evidence page, another page, none. `scripts/first_sight.py`, output `runs/data/first_sight.json` (ids, places and kinds only).
- **Credits:** 48 requests, 9.6 credits, stage limit 20. He said more credits are fine (Dec 10). The sum of the stage limits is now 430 and the cap stays 550.
- **No prediction, exploratory.** It explains the result and tests nothing.
- **Result (14:03 UTC):** Qwen3.8-27B picks a gold page on 23 of 48 screens (12 of 24 on the base model's, 11 of 24 on the trained model's), other evidence on 5, another page on 16, "none" on 1, and gave an empty reply on 3. A blind pick would hit a gold page on 9%. The gold page comes first on 2 of 48 screens. At the same moment the base model opened a gold page on 1 of 24 screens and searched again on 22, the trained model 5 and 16, OpenResearcher-30B 5 and 19 of 29. The run took 46 minutes: at temperature 0 with thinking on, a choice took 3.7 minutes on average and up to 14.
- **What the opened pages show:** different pages opened 41 (base), 184 (trained), 181 (30B model); evidence among them 54%, 27%, 51%. The student learned the habit of opening and not yet which page. `runs/data/their_bcplus.parquet` got a `different_pages` column for this (every other column unchanged).

## D32. The outcome, and how the notebook tells it

- **Sealed:** H1, H3 and H5 not met, H2 and H4 met (`runs/analysis/main.json`). The notebook says so in its opening, in section 34 and in section 38.
- **The disputed answer:** on 882 the trained model wrote "and" where the official answer has "&", and the question asks for the exact wording. I read both short answers, as the protocol asks, and would have let it pass. The sealed judge and the third judge call it wrong, so the count stays 8. Section 33 shows the second judge's 9.
- **A comparison corrected while writing:** section 32 first set "opened any evidence page" beside the paper's 86.7% for an opened gold page. It now follows gold pages alone, counted by what was on the screen.
- **The training's side effect:** asked for a last answer, the trained model states 83% on average and is right on 0 of 25. In the 480 lessons the stated confidence is never below 90%, because a filter keeps only right answers.
- **Left undone:** the sampling control of amendment 6 (18 minutes were left, 54 needed), and the optional Claude teacher of the plan (about $9, no question left that it would answer).
- **Code layout:** `tools/wrap_code.py` brought every code line of the notebook to 140 characters or fewer, with identical syntax trees.

## D33. The cold review of the finished notebook

One reviewer read the whole notebook as text, all 42 section sources and all 49 figures, without my reasoning. 25 findings. I checked each against the code and the outputs, and all of them led to a change. The ones that were more than wording:

- **The detectable gain was wrong (my bug).** `stats.detectable_gain` returned its upper limit when no gain could be found four times in five. With 5 of 34 questions differing, even a clean sweep is found only 57% of the time, and the notebook printed "14.7 points". The function now returns None there (test added). At 34 questions the sealed table's rule gives 19.5 points if 20% of the questions differ and 24.1 if 30% do. `runs/analysis/main.json` holds these two in place of the old value.
- **Evidence "in the results" counted all 20 results.** The screen shows 11 to 17 of them. Counted by what was visible, evidence was shown on 27 (base) and 29 (trained) questions, not 29 and 30. On 16 of the 21 stuck questions it had been visible before the loop began, the same number as before.
- **The copy count held one turn too many per question that a limit ended** (the empty turn our code had opened). Now 39 of 1,437 and 691 of 692.
- **The base model's 54% was missing from the text.** The untrained model chose its few pages as well as the 30B model does. The trained model opened 143 pages more, and the difference holds 27 evidence pages. So part of H2 is volume, and section 32 says so.
- **Only 17 answers were given in the test.** "1 of 68" counted questions without an answer. The judges differ on 1 of 17.
- **The 30B model ran with wider limits** (8,192 tokens per turn, none per question). Section 29 now says that the comparison is rough.
- **Causes stated as facts** (the loops feeding themselves, the lessons teaching certainty) are now offered as explanations, next to the alternatives.
- **Why the control did not run:** 18 minutes were left inside our own limit of 7.2 hours, and it needed 54.
- **The second attempt at the base test** (lost with the laptop) was missing from section 19's story.


## D34. His call for accuracy: where the questions are lost, and a second harness (Dec 10, evening)

- **His words:** "please i told you we need to make it good performaNCE ACCURACY ETC for which you have to work like an ai engineer and professional ok proper research scientist to achieve that results ok think and carry on now please". Taken as the yes to the 2 more GPU hours (about $1) I had asked for. `VM_HARD_STOP_HOURS` goes from 8.0 to 9.35 for this session.
- **Our level was the odd one.** The same untrained model is reported at 45.8% (DR Tulu 2, all 830 questions, 10 results with previews of 180 characters, sampling not stated) and 37.4% (BOUND, arXiv 2608.08768, Table 7, "before" row, each search returns the top five documents). Ours: 20.6% on 34.
- **The sampling was the wrong one (our choice).** Qwen's model card suggests temperature 0.6 without a penalty for precise coding. For general tasks it suggests temperature 1.0 with a presence penalty of 1.5, and its own language and agent benchmarks (BFCL-V4, TAU2-Bench) were run that way. We sealed the first.
- **Where the questions are lost (stored records, no GPU):**
  - 45% of the untrained model's calls are exact copies of an earlier call (1,031 of 2,281), 19% of the trained model's (479 of 2,500).
  - A page with the answer was on the untrained model's screen for 24 of 34 questions, within its first 8 calls on 23 of them and among the first five links on 22. It opened one on 6. One such page was on the screen 96 times.
  - Longer previews alone help little (`scripts/exposure.py`, `runs/data/exposure.json`): the answer would be on the screen on 18 to 21 questions with the best 100 to 150 words of each page, against 14 with 180 characters (trained model's searches: 15 to 17 against 12). The answer often stands in another part of the page than the words of the search.
  - The pages are short: the median page with an answer has about 1,100 tokens, and the answer stands in the first 2,048 on 84% of the dev questions' answer pages.
  - If each search had read its five best unread pages, the untrained model's own first 10 searches would have put a page with the answer in front of a reader on 22 of 34 questions, its first 20 on 24.
- **The second harness** (`qrkit/reading.py`, tests in `tests/test_reading.py` and `tests/test_eval_reading.py`; the sealed loop is untouched): the same model searches, reads and writes.
  - Every search hands its five best unread pages (down to place 50) to the model in a context of its own with one page (at most 2,000 tokens) and the question. The note replaces the preview. A page is read once, a rejected one a second time when a different search puts it in its first three places.
  - The searcher keeps the three browser functions and the sealed system prompt plus one paragraph. At most 40 calls and 16,384 tokens. A thought past 1,536 tokens is cut and ended with a search it only has to word. The same search four times in a row gets a notice, seven times ends the question.
  - Without an answer from the searcher, the model answers from the notes in a fresh context. Every question gets an answer.
  - Sampling: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5. Notes are written without thinking at temperature 0.
- **The reader is tested before it is used** (`vm/reader_test.py`): 378 pages with known labels on the dev questions (74 with the answer, 66 evidence, 238 others, each with the search of OpenResearcher-30B's log that found it). Two prompts. The rule, fixed before the run: the prompt that finds the most answers wins, within three points the one with fewer false answers. The notes are used only if the winner finds at least half of the answers and turns down at least a third of the other pages, otherwise each page gives its best passage. Both models get the prompt chosen on the untrained model.
- **The ceiling** (`scripts/reader_ceiling.py`, 36 credits): Qwen3.8-27B with the same prompt and the same cut keeps 95% of the answer pages and 92% of the evidence pages, names the answer on 68%, turns down 73% of the others and gives none of them an answer.
- **The session** (`scripts/run_reading.py`): both models on the 34 questions of the sealed test, which are used up and serve as a paired comparison with the old harness, and on 24 dev questions. All of it is trial and error. A claim needs fresh questions and a sealed protocol.
- **A fourth role, the planner** (added before the session's first model call): the model writes searches from different sides in a context of its own. Five are run before the searcher's first turn, three more whenever the searcher is stuck (the same search a third time, a list with no unread page left, every second thought that had to be cut, two turns without a call), at most three times. They stand in the searcher's context as turns of its own.
  - **Why:** reaching the page is the ceiling of everything else. With five pages read per search, the untrained model's own first five searches reach a page with the answer on 15 of the 34 questions, the trained model's on 12. Neighbouring searches share 30% and 41% of their words.
  - **The rule** (`vm/planner_test.py`, fixed before the run): three ways to spend the first 25 pages (the question itself as one search, five planned searches, the question and four planned ones) on the 34 used and 24 dev questions. The way that reaches an answer page on the most questions is used, on a tie the one with the question in it.
- **A rehearsal found what scripted tests cannot** (Qwen3.5-0.8B on the laptop, one training-pool question): a small model copies the instruction into its answer line. `parse_note` now drops such lines.
- **His rule of Dec 10, evening:** "listen yo ucan use VM ok + [QWEN] API CREDITS OK carry on dont run code locally ok please". Model runs, tests and analyses go to the VM. From the laptop only what needs a key that never leaves it: renting, copying, deleting, and the requests to the judges.

## D35. The first session of the second harness (Dec 10, 16:24 to 17:45 UTC), stopped when he went to sleep

- **VM 1209158** (A6000 on demand), 1.34 h, about $0.68. In all 8.64 h and $4.15. Of the 2 hours agreed for D34, 0.66 h are left (limit 9.35). Deleted at his word, everything is in `runs/vm/reading/`.
- **The 4B model can read** (378 labelled dev pages, prompt "facts"): keeps 89% of the answer pages and 85% of the evidence pages, names the answer on 62%, turns down 90% of the others, gives 1.7% of them an answer. Qwen3.8-27B: 95%, 92%, 68%, 73% (first 40 others), 0%. The rule chose "facts" over "clues" (47% found).
- **The planner lost** (58 questions, 25 pages each way): the question itself as one search reaches an answer page on 31, with four planned searches on 24, five planned ones on 18. Planned searches are now only used when the searcher is stuck. My first setting for "whole" read 5 pages instead of 25 and was stopped after a minute.
- **How deep** (`vm/depth.py`, `runs/vm/reading/runs_eval/depth.json` if copied, else the log): answer page among the first 5, 10, 25, 50, 75, 100, 200 pages for the question itself on 15, 23, 31, 40, 47, 49, 51 of 58. So the first search reads 75 pages.
- **The untrained model in the new harness on the 34 questions of the sealed test: 16 right (47%), old harness 7 (21%), trained model in the old harness 8, OpenResearcher-30B 19 by GPT-4.1.** Won 11, lost 2. Graded by the primary judge only (`scripts/quick_judge.py`). Exploratory: these questions were used to find the design. 6 dev questions finished too, not graded yet.
- **Where the rest is lost:** an answer page was noted on 28 of 35. The searcher answered 8 questions itself (7 right) and ran out of calls on 27, where the writer was right on 9. On the first 12 of those, the writer was right on 4 of 5 when a note named the right answer and on 0 of 7 when none did (`vm/why_writer.py`).
- **The last step:** with the text of the best pages and a second, closer reading, the right answer is among the candidates on 9 of 10 such questions, but simple rules still pick 4 or 5. A tournament of the nine best pages, then the writer with the first three in full: 5 of 8, the old last step 3 of the same 8. The tournament hardly changes which page is first, so three full pages may be what helps. The plain version (`--ways top3,triples`) had just started and has no results.
- **Code:** the tournament is the harness's default last step (`last_step`), 29 tests pass on the VM. `vm/serve_two.sh`, `--reader-model` and `--notes-from` let the trained model search while the untrained one reads, from the same first notes. Not run yet.
- **Next:** (1) finish the last step: top3 against the tournament on all writer questions; (2) the trained model as the searcher on the same 34; (3) the 24 dev questions; (4) fix the settings, seal a protocol, test on fresh questions from the 35th of the permutation on, with both judges; (5) the notebook. Steps 1 to 3 need about 1.5 GPU hours, step 4 about 2 for 60 questions and two systems. Beyond the 0.66 h left, he has to agree first.

## D36. Three more GPU hours, the last step chosen by a rule, then a sealed test on fresh questions (Dec 11)

- **His words (Dec 11):** to "Are you OK with about 3 more GPU hours (around $1.50) tomorrow?" he answered "yes i am ok with that", then "carry on i am back ok be intelligent and professional ok". `VM_HARD_STOP_HOURS` goes from 9.35 to 12.35. Before today 8.64 h and $4.15 were used, so 3.71 h are left. Spot first, as in D18.
- **The last step, by a rule fixed before the lab runs** (`qrkit.reading.choose_last_step`, with a test):
  - **Questions:** every question of the Dec 10 run (`runs/vm/reading/runs_eval/base_reading`, 34 used and 6 dev) that the searcher left to the writer.
  - **Ways:** `notes` (the writer reads every note, as on Dec 10), `top3` (the full text of the three best notes' pages), `tournament` (the nine best pages compared in pairs, then the three winners in full). Two drafts of each, with different seeds (`vm/writer_lab.py --ways writer,top3,duel --drafts 2`).
  - **Score:** a draft is right when the sealed judge, Qwen3.8-27B, accepts its short answer as the final message "Exact Answer: ...". A way's score is its right drafts divided by two.
  - **Rule:** the highest score wins, unless a cheaper way comes within 2.0 of it, cheapest first: notes, top3, tournament. Why: on about 30 questions a difference of two is within the noise, and a cheaper way has fewer parts that can fail on new questions.
  - `scripts/decide_last.py` grades the drafts, applies the rule and writes `notes/last_step_decision.json`, before amendment 8 is sealed.
- **The fresh test** (amendment 8, sealed after the decision and before any fresh question runs):
  - **Questions:** the test split in its sealed order from the 35th question on. The first 34 are the sealed test's, which shaped the new harness. Checked: they are exactly the sealed test's 34 in the same order, and none of the later ones has been through the new harness.
  - **H8:** the untrained model in the new harness answers a larger share of the fresh questions than it did in the old harness on the sealed 34 (7 of 34). One-sided Fisher exact test. This measures the harness, not the training.
  - **H9:** from the same first notes, with the untrained model reading and writing, the trained model as the searcher answers more of them than the untrained one. One-sided exact McNemar test.
- **The session** (`scripts/run_reading.py`, one chain on the VM): setup, the harness's tests on the VM, export, merge, the lab, a wait for the seal (`run_reading.py gate` sends the last step only if amendment 8 matches its seal and names it), base_fresh (12 in flight, a 50-minute launch window, stopped after 80 minutes), both models on one card, trained_fresh on the questions base_fresh finished, and, if time is left, the three last steps on the fresh questions (exploratory). Every run ends 22 minutes before the cap, so the copy home and the delete fit before the watchdog's 15-minute margin.
- **Timing from Dec 10's records:** the VM went from created to serving in 13 minutes. At 12 in flight 52 questions launched in 58 minutes, a question took 930 s on average and 1,486 s at most, the server held 531,792 tokens of KV cache and preempted nothing, and the searcher's context ended at 26,859 tokens on average and 47,871 at most.
- **Code before the session:** `last_step="top3"`, a check that refuses a misspelt last step, `choose_last_step`, `eval_reading.py --finished`, `scripts/decide_last.py`, the new plan in `scripts/run_reading.py`. Their tests run on the VM as the chain's second step, and pyflakes writes `logs/pyflakes.log` there.
- **The card (Dec 11, 02:24 to 02:34 UTC):** no A6000 was in stock. He said "lets use l40 spot ok", and `qrkit/gpu.py` got a `CARDS` table with the L40 (spot $0.80, on demand $1.00, pricebook dump Oct 29) and `gpu_ctl.py up --card`. An L40 spot (VM 1209871) was being created when he wrote "no listne spot of a6000 qucikky please": an A6000 spot had come free. The A6000 spot was claimed (VM 1209872, $0.40 an hour), and the L40 was deleted as soon as the provider allowed it, after 1.7 minutes. Both are in the ledger.
- **Memory for the two models on one card** (`vm/serve_two.sh`, never run before): Dec 10's A6000 showed 44.43 GiB, and vLLM at 0.60 used 8.12 GiB for weights and its own needs, 1.4 GiB for activations and 17.14 GiB of KV cache (531,792 tokens). The searcher's contexts are the long ones, so the shares go from 0.33 for the reader and 0.31 for the searcher to 0.26 and 0.36. The searcher should then hold about 200,000 tokens and the reader about 60,000, and 16.9 GiB stay free for the search engine's model (about 15 GiB). The trained run takes the searcher's reported KV cache over 19,000 tokens as its questions in flight, at least 4 and at most 10.
- **The lab and the decision (Dec 11, 02:56 to 03:07 UTC):** all 31 questions that the searcher had left to the writer, two drafts of each last step, 716 s on the GPU. Right drafts of 62 by the primary judge: notes 15, top3 24, tournament 27, so scores of 7.5, 12.0 and 13.5. By the rule, **top3** (cheaper than the tournament, 1.5 behind it). The tournament put the gold page first on 13 of the 31 questions, against 10 in the notes' own order. 64 different answers were graded, and the stage "reading" stands at 68.6 credits, all credits at 403.0.
- **Amendment 8 sealed** (`notes/hypotheses_amendment8.md`, sha256 `af1575b6...`, 03:08:07 UTC), naming `top3` and the sha256 of every file the fresh test runs, each checked to be the same on the laptop and the VM. `run_reading.py gate` sent the last step at 03:08 UTC, 9.26 running hours.

## D37. The fresh test: the untrained 4B model in the second harness level with OpenResearcher-30B (Dec 11)

- **The runs** (VM 1209872, A6000 spot): base_fresh launched 58 questions in its 50-minute window from 03:08 UTC, and all 58 finished. trained_fresh ran the same 58 with both models on one card, and all finished. Everything is in `runs/vm/reading2/`.
- **Grading** (`scripts/judge_runs.py fresh ... --reference`, both judges, one shuffled batch of 174 items, blind to the system): base_fresh 28 right, trained_fresh 24, OpenResearcher-30B's published answers to the same 58 questions 28, by the primary judge. The second judge: 28, 23 and 28. The judges agree on 98.3% of the items, and every item got a verdict. The 30B model's 58 answers had been graded in the calibration, so they came from the cache.
- **The sealed verdicts** (`scripts/analyze_fresh.py` run on the VM, sha256 `1079c0d4...` as sealed, `runs/vm/reading2/runs_eval/fresh_analysis.json`, sha256 `6e451d7f...`, the same from my early run and from the chain's own run):
  - **H8 met:** 28 of 58 right (48.3%, Wilson 35.9 to 60.8%) against the old harness's 7 of 34 (20.6%, 10.4 to 36.8%), one-sided Fisher p 0.0069. The same with the second judge.
  - **H9 not met:** with the trained model as the searcher 24 right against 28. Trained only 3, untrained only 7, one-sided McNemar p 0.95, difference -6.9 points (-17.2 to +3.4). Second judge: 23 against 28, p 0.98.
  - **Exploratory, the 30B model:** 28 against 28, a ratio of 1.00 (0.74 to 1.36, questions resampled 10,000 times, seed 0). Both right on 19, only ours on 9, only the 30B model on 9, neither on 21. The two systems run in different harnesses, so this compares whole systems. On these 58 the 30B model scored 48.3%, against its own 54.8% on all 830.
- **Who answered:** in base_fresh the searcher answered 23 questions itself, 20 of them right, and ran out of its 30 calls on 35, where the writer was right on 8. In trained_fresh the searcher answered 8 and ran out of calls on 50. A likely reason, not tested: its training trajectories ran a median of 47 tool calls, and this harness stops the searcher at 30.
- **Where base_fresh's 30 wrong answers stand** (`scripts/gap_fresh.py` on the VM, exploratory, `fresh_gap.json`): the page with the answer never found 11, read but not marked 4, marked as fitting 7, a note names the answer 8. The writer gave 27 of the 30. Of the 9 questions only the 30B model got right, a note named the answer on 5 and the page was marked as fitting on 2.
- **Cost per question** (medians, on the VM, `logs/cost_fresh.log` there): base_fresh read 165 pages in 715 s, with 30 searcher calls. trained_fresh read 50 new pages in 421 s (its first 75 came from base_fresh's notes).
- **lab_fresh** (exploratory, one draft of each last step on the 35 questions base_fresh left to the writer, graded by the primary judge with `scripts/lab_report.py`): the run as it ran 8, notes 10, top3 drafted again 10, tournament 11, all drafts by vote 11, and the right answer among any of the candidates on 13. The three last steps are within one answer of each other on new questions, and the same step drafted twice differed by two. A better choice among these drafts can add at most a few answers.
- **The VM was deleted** at 05:06 UTC after `run_reading.py end` matched every result file's rows. In all 11.23 GPU hours and $5.21 (today 2.59 h and $1.06). Qwen credits 439.0 of 550 (stage reading 81.4 of 120), Claude $0.054 of $20.
- **Reading:** on these fresh, sealed questions the untrained 4B model in the second harness answers as many as OpenResearcher-30B. What it loses lies mostly after the search: when the searcher answers it is right 20 times in 23, and when it runs out of calls the writer is right 8 times in 35. The training of Dec 10 does not help in this harness.
- **Open, each on his word:** a larger fresh test for a narrower interval (the next questions of the sealed order are still unused, and the 30B model's answers to the first 300 are already graded), letting the searcher run longer before the writer takes over, then the notebook.

## D38. More fresh questions for the comparison with OpenResearcher-30B (Dec 11, amendment 9)

- **His words (Dec 11):** to "Do you approve renting an A6000 spot again for about 3 GPU hours (about $1.20)? I would raise the limit from 12.35 to 14.35 hours and run the same sealed test on about 120 more fresh questions." he answered "yes please do it". `VM_HARD_STOP_HOURS` goes from 12.35 to 14.35, with 11.23 used.
- **Why more questions:** amendment 8's 58 put the 4B system level with the 30B model (28 against 28), but the ratio's interval, 0.74 to 1.36, is wide. More fresh questions in the same sealed order narrow it. The extension was decided after the 58 were seen, so the new questions get their own sealed hypothesis and the pooled number stays exploratory.
- **Amendment 9** (sealed 2026-12-11 05:18:30 UTC, sha256 `7d299861...`): base_more is amendment 8's base_fresh unchanged, on the test split from its 93rd question, 12 in flight, no launch in the run's last 28 minutes, the run ending 35 minutes before the cap. **H10:** on the new questions the 4B system reaches at least 0.8 of the 30B model's accuracy, met if the one-sided 95% lower bound of the ratio (5th percentile of 10,000 resamples, seed 0) is at least 0.8, the threshold of the sealed H5. Power, written down before the run: about one half if the two are truly level, about 0.85 if the 4B system is 10% better.
- **Code:** `scripts/run_more.py` (the session, its plan in `runs/chain/plan_more.json`, and `go` refuses unless amendment 9 matches its seal and names the plan's sha256), `scripts/analyze_more.py` with `tests/test_more.py` (they run on the VM in the chain's tests step), and `scripts/judge_runs.py`, which now grades the reference on every launched question, finished or not, so a question our run does not finish counts against us alone. The harness files are byte for byte amendment 8's. No trained model and no lab this time, so no adapter upload.
- **Credits:** 30 unused credits of the teacher stage (done at 204.4 of 240) move to the judge stage (now 80, 43.8 used). The total stays 550, with 439.0 used.

## D39. The 121 more fresh questions: H10 not met, the 4B system at 0.89 of the 30B model (Dec 11, amendment 9)

- **The run:** A6000 spot VM 1210075, the chain driving itself. base_more ran from 05:28 to 07:27 UTC on the test split from its 93rd question and launched 121 questions (positions 92 to 212 of the sealed order, none shared with amendment 8). All 121 finished, so no question counted as unfinished.
- **Grading:** after the run, `scripts/judge_runs.py more base_more=runs/vm/reading3/runs_eval/base_more --reference`, one shuffled batch, blind to the system. The 121 new answers cost 24.2 credits, and the reference's labels came from the calibration's cache. Labels in `runs/judge/more.json`. The primary judge gave a verdict on every item. Claude Haiku 5.5 gave none on base_more 1232 (primary judge: wrong), which takes the primary's label in the second judge's row. The judges split on 4 items (base_more 406 and 638, reference 49 and 406), an agreement of 98.3%.
- **The verdict** (`runs/vm/reading3/runs_eval/more_analysis.json`, sha256 `00a8b30a...`, computed on the VM by the sealed `scripts/analyze_more.py`):
  - our system 63 of 121 right (0.521, Wilson 0.432 to 0.608), OpenResearcher-30B 71 of 121 (0.587, 0.498 to 0.671).
  - ratio 0.887, two-sided 95% interval 0.740 to 1.063, one-sided 95% lower bound 0.763. **H10 not met** (it needed 0.80).
  - paired: ours only 15, the 30B model only 23, exact McNemar two-sided p 0.256, difference -0.066 (-0.165 to 0.033).
  - second judge: the same two counts on partly different items, lower bound 0.761, not met.
- **Exploratory, pooled with amendment 8's 58** (179 fresh questions): ours 91, the 30B model 99, ratio 0.919 (0.785 to 1.075), one-sided lower bound 0.806. Amendment 9 labels the pooled number exploratory, so it does not change H10's verdict.
- **Behaviour:** the searcher answered 44 and was right on 37. The writer answered 77, after the 30-call limit, and was right on 26. The gold page was noted on 95 of 121. Where our 58 wrong answers stood: a note names the answer 13, page marked as fitting 20, page read but not marked 9, page found but not read 3, page never found 13. Where the 23 the 30B model got and we did not stood: a note names the answer 9, page marked as fitting 7, page never found 5, read but not marked 1, found but not read 1.
- **Cost medians:** 165 pages read, 726 seconds and 30 searcher calls per question.
- **Reading:** the direction matches amendment 8 within the noise (0.89 here, 1.00 there). The weak point is still the last step. The writer is right on about a third of its answers, the searcher on 84% of the questions it answers within its 30 calls, and 33 of our 58 wrong answers had the answer in a note or on a page marked as fitting.
- **End:** `scripts/run_more.py end` copied everything to `runs/vm/reading3/`, checked the row counts and deleted the VM (HTTP 200). The provider confirms it is gone. 13.49 of the 14.35 running hours, $6.13 in all (2.26 hours and about $0.92 in this session). The watchdog is stopped and no process is left. Credits 463.2 of 550 (judge 68.0 of 80), Claude $0.065 of $20.
- **Open, on his word only:** a longer searcher, the notebook's update and title, a private GitHub repository, the blog post.

## D40. The notebook gains Part J, the second harness (Dec 11)

- **His words:** to "Should I start step 1 now, updating the notebook with the new harness and both fresh tests (no GPU)?" he answered "yup do it till repo ok for blog i wil ladvise you on thigns ok". On running the notebook here he wrote "i actually ment to dont run heavy codes you can run other codes easily no worry", so light code runs on the laptop and heavy runs go to a VM.
- **New part J, five sections** (files `38a_why.txt` to `38e_gap.txt`, sections 38 to 42, so they sort between Part I and the closing): where the first harness lost its questions (previews against depth), the reader and its test on 378 labelled pages, the last step by its rule and a first look on the used 34 (16 right, the primary judge from the cache), the two sealed fresh tests against OpenResearcher-30B (H8 met, H9 and H10 not met, the 179 pooled exploratory), and where the fresh answers are lost (searcher 57 of 67 right, writer 34 of 112, 48 of 88 wrong answers within reach). Five new figures.
- **Every sealed number is recomputed in the notebook** from the judges' labels with the sealed scripts' own functions (`analyze_fresh`, `analyze_more`, `gap_fresh`) and asserted equal to the files the VM wrote. The quick look and the fresh lab replay from the cache at no cost.
- **The closing is now Part K** (sections 43 to 45, files `39_claims.txt` to `41_reproduce.txt` unchanged in name): five new claims, three new bullets in what is not claimed, the bill with all seven machines and five new paid stages, three new rows in the table of mistakes, and the second harness's scripts in the replay steps. Section 2 checks the seals of amendments 1 to 9. The opening, the contents and the course map name Part J.
- **Checks:** `sh tools/final_checks.sh`: 126 tests pass and 1 skips (it needs `peft`, which lives on the GPU machine), lint clean, layout clean, no banned words, no placeholders, no errors, no silent cells, no provider names, no benchmark text, no keys. The humanizer's strong hits are the 10 the notebook had before, and the 41 unsourced numbers are all older ones. 250 cells, 54 figures.
