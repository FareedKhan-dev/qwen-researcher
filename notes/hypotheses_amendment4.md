# Amendment 4 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment4.sha256`) while the base run of amendment 3 was going, before the change was made in it. `notes/hypotheses.md` and amendments 1 to 3 stay as written; where they differ from this file, this file holds. Every change applies to both models alike.

## What was seen

Only counts, sizes and the server's own counters. The run started at 08:26:04 UTC. By 08:57 UTC it had launched 11 questions and finished 3: two from the first attempt that ended by answering, and one that filled its context. No answer, verdict or accuracy of any test question has been read by anyone, and neither judge has seen one.

## What went wrong

The load control of amendment 2 lets running questions hold 80% of the server's memory. From 08:42 UTC that was too much. The eight questions left over from the first attempt are long ones, and several passed 100,000 tokens. When one conversation is read back in, the server needs room for its whole context and for copies of the recurrent state made along the way. That pushed out conversations that were only waiting for a page, and those then had to be read back in too. Measured over 40 seconds at 08:55 UTC: 298,000 prompt tokens asked for, 43% of them found in the cache, 37 tokens per second generated (about 150 before).

## Changes

1. **Load control:** running questions may hold at most 55% of the memory (was 80%), with the same 6,000 tokens of headroom each and the same order. The limit is changed inside the running process. No question is stopped or started again because of it.
2. **Launch window:** it closes 80 minutes after the start of this attempt (was 60), to make up for the minutes lost since 08:42 UTC. N is every launched question, the first 10 included.
3. **Training box:** 90 minutes (was 100), to stay near the budget.

Waiting decides when a turn runs, not what the model is asked. The prompts, the sampling settings and the request seeds are the same.

## Unchanged

At most 8 questions in flight, the launch rule at 90% of the pool, every per-question limit, the order of the questions, the trained model on exactly the base model's N with no window, the training data and recipe, the rule that the final adapter is the result, the judges, the hypotheses H1 to H5, and every test and statistic.
