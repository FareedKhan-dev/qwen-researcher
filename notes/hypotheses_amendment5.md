# Amendment 5 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment5.sha256`) while the base test was still running and before the training run had started, so before a trained model existed. It adds one exploratory measure. It changes nothing in `notes/hypotheses.md` or in amendments 1 to 4.

## What was seen

The records of the first 17 finished questions of the base test: how each one ended, the number of tokens in each turn, and how many documents each search returned for the first time. Only counts. No final answer, verdict or accuracy of any test question has been read by anyone, and neither judge has seen one.

On 9 of these 17 questions the base model sends the same search, or nearly the same one, again and again until a limit ends the question. The longest such run is 84 searches. None of the 6 questions it had answered by then shows this.

## The measure

- A search brings **nothing new** when every document it returns was already returned by an earlier search on the same question.
- A model is **stuck** on a question when at least 10 searches in a row bring nothing new. Opening a page or searching inside one neither counts nor breaks the run.

Both are read from the run's records (the document ids of every search), with no judge. The limit of 10 was chosen after seeing the base records. On the 17 questions any limit from 6 to 22 marks the same nine.

## The prediction (E1, exploratory)

The trained model is stuck on fewer of the N questions than the base model. Test: the one-sided exact McNemar test on the per-question indicator, with the two-sided p beside it.

It is reported as exploratory, beside H1 to H5 and never in place of one of them.
