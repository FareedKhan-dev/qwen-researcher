# Sealed hypotheses and protocol (Dec 9 2026)

Written and hashed (`notes/hypotheses.sha256`) before any scored BrowseComp-Plus run, dev or test. A change after this point goes into a separate amendment file with its own hash, written before the runs it covers. Every value below is also in `qrkit/config.py` or the named script.

## 1. Questions and splits

- The 830 BC+ query ids, permuted with seed 20261209 (`qrkit/bcplus.permutation`).
- **test:** the permutation from its start (767 ids). **dev:** its last 60. **smoke:** the 3 before dev. Dev and smoke ids never enter a test result.
- The decrypted items: `runs/bcplus/eval_items.jsonl`, sha256 prefix `5d076d61f070cc11` (git-ignored).

## 2. Size rule for the test runs

- **Base model:** questions launch in permutation order, at most 10 in flight, and a launch waits while the running contexts fill 70% of vLLM's KV pool. The box is 80 minutes, and no question launches in its last 25 minutes. **N is the number launched.**
- **Trained model:** exactly those N ids (`vm/eval_run.py --same-as`), under the same rule, in its own 80-minute box.
- A question still running when its box closes is stopped and scored unanswered. Unanswered-by-deadline counts are printed per model, and H1 is repeated on the questions both models finished, as a sensitivity row.

## 3. Systems

- **base:** Qwen3.5-4B's text weights written as `Qwen3_5ForCausalLM` by `vm/export.py base`, served by vLLM 0.32.0 in bf16, with logprob parity against transformers checked first.
- **trained:** the same export path after merging the final LoRA adapter (`vm/export.py merge`), with parity against PEFT checked first.
- **reference:** OpenResearcher-30B-A3B's published BC+ outputs for the same N ids, with their GPT-4.1 verdicts, judged again by our judges. Never part of a test.

## 4. Agent protocol (identical for both models)

- System prompt: the browser description, the answer format and the date line (`config.DATE_LINE`), with the three tools in `config.TOOLS`. User turn: "Question: " plus the question.
- Prompts go to vLLM as token ids, append-only, built by the same segment builder as the training data.
- Sampling on every request: temperature 0.6, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repetition penalty 1.0, seed from sha256 of the question id and turn.
- Caps: 100 turns; 8,192 new tokens per turn, clamped so the prompt plus the turn fits 131,072 tokens; 64K generated tokens per question; a 60-minute wall-clock safety net.
- Endings: a turn with a call runs it. The first turn without a call after `</think>` ends the episode, and its text is the answer. A turn with neither a call nor answer text is resampled up to 3 times. Every ending is recorded by kind.
- Retrieval: the Qwen3-Embedding-8B query encoder in fp16 with the official Tevatron index, top 10, 180-character snippets from our port of their Lucene path (96.7% identical on 20,043 logged results, D12).

## 5. Training (one run, the result fixed by rule)

- Data: the sealed selection order, used in order, 8 trajectories per update, one per micro-batch, no packing. `runs/data/selection.json` sha256 prefix `0243c1b3091c3dfc`, `train.npz` `7bac928f0377084a`, `held_out.npz` `80ccfed62220a9b6`.
- LoRA r 64, alpha 128, dropout 0, on every linear layer of the 32 decoder layers (q, k, v, o, in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj, gate, up, down). AdamW, betas (0.9, 0.98), weight decay 0, gradient clip 1.0. Learning rate 1e-4 with linear warmup over 8 updates, then cosine to 1e-5, the last update fixed at update 8 from the measured speed.
- Box: min(135, 60 x (7.5 - h) - 110) minutes, where h is the VM's running hours when training starts and 110 minutes covers the trained test box plus merging, parity, serving and the final pull. The watchdog deletes the VM at 7.75 h.
- **The adapter at the end of the box is the result.** No checkpoint is chosen by any BC+ score.

## 6. What the dev split is for

- The base model on dev (Phase A) checks the harness and measures the time per question. Nothing about the trained model is chosen from it.
- If he grants GPU hours beyond the 8.0 h cap for recipe trials, candidates are compared on dev only, under a pick rule sealed in an amendment before any trained-model dev result exists.

## 7. Judges

- Judges see the final message only.
- **Primary:** Qwen3.8-27B, thinking off, with the BrowseComp grader template from OpenAI's simple-evals (MIT). **Second:** Claude Haiku 5.5 on every item.
- Base, trained and reference outputs are judged together, in one shuffled batch, blind to the system.
- **Calibration first:** both judges grade 300 of OpenResearcher-30B's published BC+ outputs; agreement with GPT-4.1 and Cohen's kappa are printed. If the primary judge agrees on fewer than 95% (H4 not met), Claude Haiku 5.5 becomes the primary judge.
- Items the two judges disagree on are read by me, then adjudicated by Claude Sonnet 5.5 blind to the system. That gives a sensitivity row, never the headline.

## 8. Hypotheses

| # | Prediction | Test |
|---|---|---|
| H1 (primary) | The trained model answers more of the N test questions correctly than the base model | One-sided exact McNemar at 0.05 on the primary judge's labels; two-sided p printed beside it. Headline: the paired difference with its 95% bootstrap interval, and the gain detectable at the realized N |
| H2 | It opens a gold or evidence document on more questions | One-sided exact McNemar at 0.05 on the per-question indicator (judge-free) |
| H3 | It generates fewer tokens per question | One-sided Wilcoxon signed-rank at 0.05 (judge-free) |
| H4 | Qwen3.8-27B agrees with GPT-4.1 on at least 95% of 300 OpenResearcher outputs | Agreement and kappa; the switch rule in section 7 |
| H5 (exploratory) | Its accuracy is at least 0.8 times OpenResearcher-30B's on the same questions | The ratio with a bootstrap interval |

Everything else in the analysis is exploratory and is labelled so.

## 9. Statistics

- Paired bootstrap over questions: 10,000 resamples, seed 0. Wilson intervals for each accuracy.
- Power, computed before any run (one-sided exact McNemar at 0.05, 80% power), the smallest gain detectable:

| N | 20% discordant | 30% discordant |
|---|---|---|
| 60 | 15.0 points | 18.5 points |
| 80 | 13.0 points | 16.0 points |
| 100 | 12.0 points | 14.5 points |
| 120 | 11.0 points | 13.0 points |
| 150 | 9.5 points | 12.0 points |

From a base near 46% (DR Tulu 2's figure for this model and index), a gain that size from about 800 LoRA trajectories is a large one, so a null H1 is a likely and reportable outcome. H2 and H3 are the well-powered claims.

## 10. Deviations from OpenResearcher's evaluation (both models alike)

- The first N of the seeded order, not all 830.
- Temperature 0.6, top-p 0.95, top-k 20 (Qwen's thinking setting for precise tasks), not 1.0 and 1.0.
- At most 100 turns, not 200; the episode ends at the first turn without a call.
- A Qwen judge calibrated against their GPT-4.1 verdicts, not GPT-4.1.
- Snippets from our port of their Lucene highlighter.
