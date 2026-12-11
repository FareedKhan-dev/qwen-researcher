# Amendment 8 to the sealed protocol (Dec 11 2026): the second harness on fresh test questions

Written and hashed (`notes/hypotheses_amendment8.sha256`) after the last step was chosen by its rule and before any fresh question was run. It adds a new test with two hypotheses, H8 and H9. Nothing in sections 1 to 10 or in amendments 1 to 7 changes, and the verdicts on H1 to H5 stand as reported.

## What was seen before this was written

- The second harness (`qrkit/reading.py`, D34 to D36) was built and tuned on the 34 questions of the sealed test and on 24 dev questions. On the 34 it got 16 right with the untrained model, against 7 in the old harness, by the primary judge alone. Those questions are used up for claims.
- The last step was chosen by the rule of D36, fixed before the lab ran, on the 31 questions of that run that the searcher left to the writer (all 31 that the rule names), two drafts each, graded by the primary judge (`notes/last_step_decision.json`, written 2026-12-11 03:07:10 UTC). Right drafts of 62: notes 15, top3 24, tournament 27, so scores of 7.5, 12.0 and 13.5 per question set. The tournament scored highest, and top3 is cheaper and within 2.0 of it. **The last step of this test is `top3`.**
- No question from the 35th of the test split's sealed order on has been run through the second harness, and no answer of our systems to any of them has been graded. The judge calibration (H4) graded OpenResearcher-30B's published outputs for the first 300 questions of the order. That concerns the reference only.

## 1. Questions and size

- The test split in its sealed order (section 1, `runs/bcplus/eval_items.jsonl` with the same sha256 prefix `5d076d61f070cc11`), from its 35th question on (`vm/eval_reading.py --split test --skip 34`).
- **base_fresh:** questions launch in that order, at most 12 in flight, for 50 minutes after the first launch. **N is the number launched.** The run is stopped 80 minutes after it starts, or 35 minutes before the GPU cap, whichever comes first. A question still running then counts as unanswered.
- **trained_fresh:** the questions base_fresh finished, in the same order (`--ids runs/eval/base_fresh/launched.jsonl --finished`), until all are done or until 35 minutes before the GPU cap. A question still running then counts as unanswered. Questions in flight: the KV cache that the searcher's server reports, divided by 19,000 tokens, at least 4 and at most 10.
- If the machine is lost during a run, the run resumes on a new machine where it stopped: finished questions are kept, unfinished ones start again, and the launch window counts only the time the run was going.
- The machine: one RTX A6000 spot (VM 1209872), driver 570.195.03, vLLM 0.32.0, the GPU cap at 12.35 running hours (D36).

## 2. Systems

- **old:** the sealed test's result for the untrained model in the old harness, 7 of 34 by the primary judge (`runs/judge/test.json`, system "base"). It is not run again.
- **new (base_fresh):** the untrained model (section 3's base export) in every role of the second harness, with the settings of `qrkit.reading.Settings` as hashed below, the reader prompt "facts" and the first search chosen on Dec 10 (the question itself as one search, 75 pages read for it, from the two choice files hashed below), and the last step `top3`: when the searcher gives no answer, the writer reads the full text of the three best notes' pages, cut to 2,000 tokens each. Sampling as in D34: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5 for the searcher, the planner and the writer, temperature 0 for the reader.
- **trained (trained_fresh):** the same, except that the trained model (section 3's merged export) searches, and the notes of the first search come from base_fresh's record of the same question (`--notes-from`). The untrained model reads, plans and writes. The two systems differ only from the searcher's first turn on.
- **reference:** OpenResearcher-30B's published outputs for the same questions, graded again by our judges. Never part of a test.

## 3. Judges

As section 7: the final message only, Qwen3.8-27B as the primary judge and Claude Haiku 5.5 as the second, every system in one shuffled batch, blind to the system (`scripts/judge_runs.py fresh`). No fresh answer is graded before both runs have ended. An item the primary judge gives no verdict on takes the second judge's label, and such items are counted.

## 4. Hypotheses

| # | Prediction | Test |
|---|---|---|
| H8 | The new harness with the untrained model answers a larger share of the N fresh questions than the old harness answered of the sealed 34 (7 of 34) | One-sided Fisher exact test at 0.05 on the primary judge's labels, both shares with Wilson intervals |
| H9 | With the trained model as the searcher, more of the questions base_fresh finished are answered right than with the untrained one | One-sided exact McNemar test at 0.05 on the primary judge's labels, with the paired difference and its 95% bootstrap interval |

H8 compares two samples of different questions from the same sealed order, so it is not paired. It measures the harness, not the training. Sensitivity rows, never the headline: H9 on the questions both runs finished, and both hypotheses with the second judge. The analysis is `scripts/analyze_fresh.py`, hashed below, and runs on the VM.

## 5. Exploratory, labelled so

- **How close the 4B model comes to OpenResearcher-30B,** a mixture of experts with about seven times its weights and a similar number active per token: the new harness's accuracy over OpenResearcher-30B's on the same N questions, both by our primary judge, as a ratio with its 95% bootstrap interval (questions resampled, 10,000 draws, seed 0). The original H5 asked for 0.8 of the 30B model's accuracy, and in the old harness the trained model reached 0.40 (8 against 20 on the sealed 34). The same question is asked here of the new harness, without a test.
- The judges' agreement, who answered (the searcher or the writer), and how often a page with the answer was found, read and noted.
- If time is left after trained_fresh: the three last steps on base_fresh's questions that went to the writer, one draft each (`runs/eval/lab_fresh`), to see whether the rule's choice holds on new questions.

## 6. Code and inputs as they run (sha256, identical on the laptop and the VM)

```
f6a266b36d87db9bcb9346f3ecfdcd1dda08274d71e04b1dba1ba5bda08e0018  qrkit/reading.py
f8a6722cd580ccecf5fb0491a3c7ffa19de68c84fc381ae586d989c9e428889b  qrkit/stats.py
ec8affa00b0cfd506976060a0235de3b7123ad0466b19f96a2aa9673591bfac0  qrkit/template.py
4765cc856e27713a51c29c554a78fdd95933d3282896d23d4699253452187d76  qrkit/browser/passages.py
c62138256e18cb5f6621987f0b0cbeb6d427823e6bb89ac3ab060dce67516702  vm/eval_reading.py
08bcb1cf94a1aa5629126bd80498a8d34a307b2db583ff9be931e7cb475fc280  vm/writer_lab.py
913084495fc87901e60190e86216c006e015b0918b50d69b8253dde97c43979a  vm/serve_two.sh
a316bfc62070e587484e4e8d48b0b48bed5ba52fa7b3914dd61c282287faf045  vm/chain.py
1079c0d4959ae0613968e2533438a11b6e71bd553a21c375a6fa287085734440  scripts/analyze_fresh.py
98409a3760abc1f379d7fba7fc9fa7e6ac5c2c5084f4b3bae748d5fc172eb5aa  runs/chain/plan.json
4b4e95be735beb52107aafccbfd609cc50ff2371e18f4fd547062d7abde14bf3  runs/eval/reader_test/choice_base.json
2e9b6b76c60d73f6681e589f6faad2192d7a514fa7237ab3a3d13ac3f1836762  runs/eval/planner_test/choice_base.json
```
