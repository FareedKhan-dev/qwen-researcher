# A 4B Qwen Model as a Deep Research Agent on One GPU

OpenResearcher's recipe ([arXiv 2603.20278](https://arxiv.org/abs/2603.20278)) teaches a small model to do deep research by
training it on a large teacher's recorded research in a closed web. This repository applies the recipe to **Qwen3.5-4B** on
one rented 48 GB card, tests it on **BrowseComp-Plus** under predictions that were sealed by hash before the test, and then
builds a second harness around the same model, untrained, that brings it close to **OpenResearcher-30B**.

Everything here comes from real runs: the package, the GPU-side scripts, the sealed predictions with every later amendment,
the decision log, the judges' labels, and a course notebook of 250 cells and 54 figures that ships executed.

## Results

| System | Questions | Right |
|---|---|---|
| Qwen3.5-4B as it comes, first harness | the sealed test, 34 | 7 |
| Qwen3.5-4B after LoRA on 480 lessons, first harness | the same 34 | 8 |
| Qwen3.5-4B as it comes, **second harness** | 58 fresh questions | **28** |
| OpenResearcher-30B, its published answers | the same 58 | 28 |
| Qwen3.5-4B as it comes, **second harness** | 121 more fresh questions | **63** |
| OpenResearcher-30B, its published answers | the same 121 | 71 |

Every answer was graded by Qwen3.8-27B, which agrees with the paper's GPT-4.1 judge on 97.0% of 300 published
answers, and by Claude Haiku 5.5 as a second judge in the same shuffled batch.

**The sealed predictions, as they came out:**

- **H1, training raises accuracy: not met.** 8 against 7 of 34, one-sided p 0.50.
- **H2, the trained model opens evidence on more questions: met.** 16 against 10, one-sided p 0.035.
- **H3, it writes fewer tokens: not met.** Median 13,692 against 18,246, one-sided p 0.063.
- **H4, our judge grades like the paper's: met.** 97.0% agreement, kappa 0.939.
- **H5, 0.8 of the 30B model's accuracy (exploratory): not met.** 0.40, interval 0.19 to 0.62.
- **H8, the second harness answers more than the first: met.** 28 of 58 against 7 of 34, one-sided Fisher p 0.0069.
- **H9, the trained model searches better in the second harness: not met.** 24 against 28 of 58.
- **H10, at least 0.8 of the 30B model's accuracy on 121 new questions: not met.** Ratio 0.887, two-sided interval
  0.740 to 1.062, one-sided lower bound 0.763.

All 179 fresh questions together give 91 against 99, a ratio of 0.919 with a lower bound of
0.806. That number is exploratory, because the second batch of questions was added after the first had been seen.

**In short:** training on 480 of the teacher's lessons changed how the student works and left its accuracy where it was.
Changing the harness did more: the untrained model reads every page it is shown, in a context of its own, and searches from its notes. When
its searcher answers, it is right on 57 of 67. When the searcher runs out of calls and a writer
answers from the best pages, it is right on 34 of 112.

## What is in here

| Path | What it holds |
|---|---|
| `qrkit/` | the package: the browser rebuilt over the closed web, the agent loop, the second harness (`reading.py`), the data conversion and filters, the judges, the statistics, the GPU control |
| `vm/` | what runs on the GPU machine: setup, serving, the evaluation loops, LoRA training, merging, the checks, and `chain.py`, which drives a whole session by itself |
| `scripts/` | one script per stage on the laptop: downloads, data preparation, grading, analyses, and the session drivers |
| `tests/` | offline tests with fake models |
| `notebook/` | the course notebook, its section files and its figures |
| `notes/` | the sealed predictions (`hypotheses.md` and amendments 1 to 9, each with its `.sha256`), the decision log, the facts log with sources, and `publication_changes.md` |
| `runs/` | the results that hold only ids and numbers: the judges' labels, the sealed analyses, the run settings, the GPU ledger (see `runs/README.md`) |
| `tools/` | the checks the notebook passes: prose, layout, numbers, keys, and the scan for benchmark text |

## What is not in here, and why

- **No benchmark text.** BrowseComp-Plus ships its questions and answers encrypted with a canary, so that they stay out of
  training data. This repository holds question ids and counts only. The decrypted items, the models' conversations and the
  cache of model answers all quote the benchmark, so they stay out. `tools/bc_scan.py` checks every file for it.
- **No trained weights.** The questions behind the training trajectories are licensed CC-BY-NC-4.0.
- **No code from OpenResearcher.** Their repository carries no licence. We read it to understand the method and wrote our own.

Because the model answers are not here, the notebook cannot replay from this repository alone. It ships with every output.

## Reproducing

```bash
git clone https://github.com/FareedKhan-dev/qwen-researcher.git
cd qwen-researcher
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[test]"
.venv/bin/python scripts/fetch_test_data.py   # what the tests read, at the revisions the study used
.venv/bin/python -m pytest
```

The full study needs keys and a rented 48 GB card. Set the environment variables that `qrkit/config.py` and `qrkit/gpu.py`
read: `QR_QWEN_BASE_URL` and `QR_QWEN_KEY_FILE` for an OpenAI-compatible endpoint that serves Qwen, `QR_CLAUDE_KEY_FILE`,
and `QR_GPU_CLOUD_API`, `QR_GPU_CLOUD_KEY_FILE`, `QR_GPU_CLOUD_REGION` and `QR_GPU_CLOUD_ENVIRONMENT` for the GPU cloud, and name its
machine types in `CARDS` in `qrkit/gpu.py`. Then run the stages in the order of the notebook's last section:
`scripts/download.py`, `scripts/prepare_data.py`, `scripts/judge_calibration.py`, the GPU sessions, `scripts/judge_runs.py`
and the analyses. Every paid call is cached and priced, and every budget is a hard stop in code.

## What it cost

Rented 48 GB cards for 13.49 hours in 7 sessions, RTX A6000s and one L40 for two minutes, $6.13 in all. 463.2 credits for the Qwen models behind an
API, billed per request. $0.065 for Claude.

## Licence

The code is MIT (`LICENSE`). The grader text is OpenAI's simple-evals template, MIT, and other parts are listed in
`THIRD_PARTY_NOTICES.md`.

## Citation

```bibtex
@misc{khan2026qwenresearcher,
  author = {Fareed Khan},
  title  = {A 4B Qwen Model as a Deep Research Agent on One GPU},
  year   = {2026},
  url    = {https://github.com/FareedKhan-dev/qwen-researcher}
}
```
