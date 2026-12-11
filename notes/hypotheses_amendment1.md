# Amendment 1 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment1.sha256`) before any test question of either model ran. `notes/hypotheses.md` (sha256 `1fa60966...`, sealed Dec 9 2026 17:56:18 UTC) stays as written; where the two differ, this file holds. Every change applies to both models alike.

## What was seen, and on which questions

Only the base model has run, on the 3 smoke questions and the first 2 dev questions (Dec 9, before the VM was deleted for the night). No test question has been run by any model.

- **Speed:** with ten questions in flight, decoding fell from about 250 to 128 tokens per second while their contexts filled the KV pool from 25% to 91%, and the contexts were still growing.
- **Waste:** of 208 turns, the median is 144 tokens and the 99th percentile 1,472. One turn passed 2,048: a runaway that used four tries of 8,192 tokens, 33K of the 93K tokens the five questions generated.
- **Simulation** (`tools/sim_eval.py`, step time fitted to the server's own log, the five real episodes replayed): the sealed settings would launch about 27 test questions and overflow the KV pool while doing it. The settings below launch about 56 (48 to 68 in 80% of runs), with the pool peaking near 92%.

## Changes

1. **In flight:** at most 8 questions (was 10); a launch also waits while live contexts fill 90% of the KV pool (was 70%).
2. **Per turn:** at most 4,096 new tokens (was 8,192). An empty turn is resampled once (was 3 times).
3. **Per question:** at most 32,768 generated tokens (was 65,536). Turns (100), context (131,072) and the 60-minute wall-clock safety net stay.
4. **Size rule:** the base model launches test questions, in the sealed order, for **80 minutes** (was an 80-minute box with no launch in its last 25 minutes). **N is the number launched.** Every launched question then runs to its own limits; no question of either model is stopped by a deadline. The trained model runs exactly those N questions, in the same order, with no window. Launches are recorded as they happen (`launched.jsonl`), so a crash cannot change N.
5. **Training box:** min(135, 60 x (7.3 - h) - 125) minutes, where h is the running hours when training starts, so the whole session ends near 7.3 running hours, about 3 USD in all (his Dec 10 budget).
6. **Dev:** the dev run stopped after 2 questions and is not rerun. Nothing was chosen from it.

## Unchanged

The question order and splits, the agent protocol apart from items 1 to 3, sampling, retrieval, the training data and recipe, the rule that the final adapter is the result, the judges and their calibration rule (H4 was met on Dec 9, so Qwen3.8-27B is the primary judge), the hypotheses H1 to H5, every test and statistic, and the power table. The deviations from OpenResearcher's evaluation now also include the per-turn and per-question token limits above.
