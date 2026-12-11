# Amendment 3 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment3.sha256`) before any further test question ran. `notes/hypotheses.md` and amendments 1 and 2 stay as written; where they differ from this file, this file holds. Every change applies to both models alike.

## What was seen

Only counts. The base run restarted under amendment 2 at 03:33 UTC. At 03:47 UTC it had launched 14 questions and finished 6. About 35 minutes after the restart the laptop that drove it had to go off. The machine was a spot one, which cannot be paused, its results could not be copied, and it was deleted. No answer, verdict or accuracy of any test question has been read by anyone, and neither judge has seen one.

## Changes

1. **The base run starts once more.** The 2 questions that finished in the first attempt keep their results, as amendment 2 says. Every other question runs from its first turn. Nothing of the lost second attempt is used.
2. **Launch window:** 60 minutes from the start of this attempt (was 80). N is every launched question, the first 10 included.
3. **Training box:** 100 minutes, fixed (was min(135, 60 x (7.3 - h) - 125)). Training still takes the sealed order from its start, still fixes its last update from the speed measured over the first 8 updates, and still ends early if it reaches the end of the data.
4. **A training check before the base run:** two updates on the 4 longest training trajectories, to test memory, kernels, speed and the merge. Its adapter is not used.
5. **Who drives the run:** the machine runs every step after the gates by itself (`vm/chain.py`), so the laptop can go off without stopping it. This decides nothing about what a model is asked.

## Why these numbers

2.30 of the running hours are used. The budget is about 3 USD in all, and the card free today is the same RTX A6000 on demand instead of spot. `tools/sim_window.py` replays the seven finished base episodes at the server speed measured on Dec 9, under the rules of amendments 1 and 2: a 60-minute window launches about 50 questions (44 to 56), and the last one ends about 13 minutes after the window. The training check ran at about 1,460 tokens per second with a peak of 26.2 GiB, so 100 minutes cover about 500 of the 800 trajectories in the sealed order. Two test runs of that length, the training and the steps between them fit the budget.

## What this costs

At N = 50 the smallest gain H1 detects 80% of the time is 16.3 points with 20% discordant pairs and 19.9 points with 30% (same computation as the sealed power table). The training dose is also smaller than the 600 to 800 trajectories planned. A null H1 was already a likely outcome and is now likelier. H2 and H3 stay the claims with more power.

## Unchanged

At most 8 questions in flight, the launch rule at 90% and the load control at 80% of the pool, every per-question limit, the order of the questions, the trained model on exactly the base model's N with no window, the training data and recipe, the rule that the final adapter is the result, the judges, the hypotheses H1 to H5, and every test and statistic.
