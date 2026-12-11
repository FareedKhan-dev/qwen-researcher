# Amendment 2 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment2.sha256`) while the base model's first test attempt was running, before its restart. `notes/hypotheses.md` and `notes/hypotheses_amendment1.md` stay as written; where they differ from this file, this file holds. Every change applies to both models alike.

## What was seen

Only counts and the server's own load lines. The base test run started at 03:09:21 UTC. By 03:31 it had launched 10 questions and finished 2 (both ended by answering). No answer, verdict or accuracy of any test question has been read by anyone, and neither judge has seen one.

## What went wrong

From 03:20 the eight running contexts together outgrew the server's KV pool (640,967 tokens). Amendment 1 holds back new launches when the pool is 90% full, but nothing held back questions that were already running, and contexts only grow. With no room left, the server dropped one conversation to read another back in on every turn. Generation fell from about 140 to about 14 tokens per second, with no preemption reported. Amendment 1's simulation had replayed five shorter episodes and did not show this.

## Changes

1. **Load control** (`vm/eval_run.py`, `Residency`): running questions may hold at most 80% of the KV pool, counting 6,000 tokens of headroom each. When their contexts outgrow that, the questions launched last wait between turns until an older one ends. The oldest question always runs. Waiting decides when a turn runs, not what the model is asked: the prompt, the sampling settings and the request seeds are the same. Time spent waiting does not count toward the 60-minute safety net.
2. **Restart of the base run:** the 2 finished questions keep their results. The 8 launched and unfinished questions start again from their first turn. The 80-minute launch window starts again at the restart. N is every launched question, the first 10 included.
3. **Training box:** the formula of amendment 1 is unchanged, min(135, 60 x (7.3 - h) - 125) minutes. The base run now ends later, so the box may come out shorter than 135 minutes.

## Unchanged

At most 8 questions in flight, the launch rule at 90%, every per-question limit, the order of the questions, the trained model on exactly the base model's N with no window, the training data and recipe, the rule that the final adapter is the result, the judges, the hypotheses H1 to H5, every test and statistic, and the power table.
