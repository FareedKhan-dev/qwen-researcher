# Amendment 9 to the sealed protocol (Dec 11 2026): more fresh questions, the 4B model against OpenResearcher-30B

Written and hashed (`notes/hypotheses_amendment9.sha256`) before any of its questions was run. It adds one hypothesis, H10. Nothing in sections 1 to 10 or in amendments 1 to 8 changes, and the verdicts on H1 to H5, H8 and H9 stand as reported.

## What was seen before this was written

- Amendment 8's fresh test (D37), on the test split's questions 35 to 92 of the sealed order (58 questions): the untrained model in the second harness was right on 28 by the primary judge, and OpenResearcher-30B's published answers to the same questions on 28, a ratio of 1.00 (0.74 to 1.36). Amendment 8 labelled that ratio exploratory. H8 was met and H9 was not.
- He agreed to about 3 more GPU hours to run the same system on more fresh questions ("yes please do it", Dec 11). The cap goes from 12.35 to 14.35 running hours, of which 11.23 were used. The decision to run more was taken after the 58 had been seen, so the 58 are not part of this amendment's hypothesis.
- No question from the 93rd of the test split's sealed order on has been run through either harness, and no answer of our systems to any of them has been graded. The judge calibration graded OpenResearcher-30B's published answers to the first 300 questions of the order. That concerns the reference only, and those labels come from the cache.

## 1. Questions and size

- The test split in its sealed order (`runs/bcplus/eval_items.jsonl`, sha256 prefix `5d076d61f070cc11`), from its 93rd question on (`vm/eval_reading.py --split test --skip 92`), so no question overlaps the sealed 34 or amendment 8's 58. The analysis checks the overlap.
- **base_more:** questions launch in that order, at most 12 in flight. The run ends 35 minutes before the GPU cap, and no question launches in its last 28 minutes (the longest question of amendment 8 took 23.5 minutes). **N is the number launched**, about 100 to 120 by the timing of amendment 8. A question still running when the run ends counts as wrong for our system, and the reference is graded on it all the same.
- If the machine is lost during the run, the run resumes on a new machine where it stopped, as in amendment 8.
- The machine: one RTX A6000 spot, vLLM 0.32.0, the GPU cap at 14.35 running hours.

## 2. Systems

- **new (base_more):** amendment 8's base_fresh, unchanged: the untrained model in every role of the second harness, the settings of `qrkit.reading.Settings` as hashed below, the reader prompt "facts" and the first search from the two choice files hashed below, the last step `top3`, and the sampling of D34. The analysis checks that the run's settings record is the same text as base_fresh's.
- **reference:** OpenResearcher-30B's published answers to the same questions, graded by our judges. It ran in its own harness, so this compares whole systems.

## 3. Judges

As amendment 8: the final message only, Qwen3.8-27B as the primary judge and Claude Haiku 5.5 as the second, one shuffled batch, blind to the system (`scripts/judge_runs.py more base_more=... --reference`). The reference is graded on every question base_more launched, finished or not (D38). No answer of base_more is graded before the run has ended. An item the primary judge gives no verdict on takes the second judge's label, and such items are counted.

## 4. Hypothesis

| # | Prediction | Test |
|---|---|---|
| H10 | On the N new questions, the untrained 4B model in the second harness reaches at least 0.8 of OpenResearcher-30B's accuracy on the same questions | The ratio of right answers, ours over the 30B model's, with 10,000 resamples of the questions (seed 0). Met if its one-sided 95% lower bound, the 5th percentile, is at least 0.8. Reported with the two-sided 95% interval, both shares with Wilson intervals, the paired difference with its 95% bootstrap interval and a two-sided exact McNemar test. Primary judge's labels |

- **Why 0.8:** the sealed H5 asked for 0.8 of the 30B model's accuracy. **Why one-sided:** the claim has a direction, as H1, H8 and H9 had.
- **Power, stated before the run:** with about 110 questions, both systems near 48% and about a third of the questions answered right by only one of them (as in amendment 8), the lower bound sits about 0.18 below the observed ratio. If the two systems are truly level, H10 is met about half the time. If the 4B system is truly 10% better, about 85% of the time, and if it is 10% worse, about a quarter of the time. A miss is therefore weak evidence against parity.
- **Sensitivity:** H10 with the second judge.
- The analysis is `scripts/analyze_more.py`, hashed below, and runs on the VM.

## 5. Exploratory, labelled so

- **All fresh questions together:** amendment 8's 58 and the new ones, the same ratio and intervals. It is the best estimate of how close the 4B model comes, with the caveat that the extension followed the 58.
- Both shares with Wilson intervals, who answered (the searcher or the writer), how far each wrong answer came (the stages of `scripts/gap_fresh.py`), the cost per question (pages read, seconds, searcher calls) and the judges' agreement.

## 6. Code and inputs as they run (sha256)

```
f6a266b36d87db9bcb9346f3ecfdcd1dda08274d71e04b1dba1ba5bda08e0018  qrkit/reading.py
f8a6722cd580ccecf5fb0491a3c7ffa19de68c84fc381ae586d989c9e428889b  qrkit/stats.py
ec8affa00b0cfd506976060a0235de3b7123ad0466b19f96a2aa9673591bfac0  qrkit/template.py
4765cc856e27713a51c29c554a78fdd95933d3282896d23d4699253452187d76  qrkit/browser/passages.py
c62138256e18cb5f6621987f0b0cbeb6d427823e6bb89ac3ab060dce67516702  vm/eval_reading.py
a316bfc62070e587484e4e8d48b0b48bed5ba52fa7b3914dd61c282287faf045  vm/chain.py
1079c0d4959ae0613968e2533438a11b6e71bd553a21c375a6fa287085734440  scripts/analyze_fresh.py
98d007d46eca52ee91d02126bb9a33fb4bf780750944caf8308578989af37205  scripts/gap_fresh.py
50909515e48d5b96a7f0f85a149ea34e493800406123e0f74187fa0866272daf  scripts/analyze_more.py
f80171d4a903a2ed36ea7eb884495afc817a1cd84b82e13d1035883d383dcb5f  scripts/judge_runs.py
09aeea5df2f1cd5593147a6ab09185bf765d41a41ef676b3a9130487cc610122  scripts/run_more.py
57baf4ecd5c5a7a3a8dfc994169c712ee4a584886c0fa09d3ca9863df2035003  runs/chain/plan_more.json
4b4e95be735beb52107aafccbfd609cc50ff2371e18f4fd547062d7abde14bf3  runs/eval/reader_test/choice_base.json
2e9b6b76c60d73f6681e589f6faad2192d7a514fa7237ab3a3d13ac3f1836762  runs/eval/planner_test/choice_base.json
40c0663b28d324892d21767aca23c402490f132ba198f729f8c32fb37f68183f  runs/eval/base_fresh/settings.json
```

The first seven lines and the two choice files are the same as in amendment 8. On the laptop the choice files and base_fresh's settings are kept under `runs/vm/reading/runs_eval/` and `runs/vm/reading2/runs_eval/`, and `scripts/run_more.py go` copies them to the paths above on the VM.
