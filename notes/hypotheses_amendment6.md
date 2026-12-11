# Amendment 6 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment6.sha256`) while the last questions of the base test were running, before the training had started. It adds one control run. It changes nothing in the sealed comparison between the base model and the trained model. No final answer, verdict or accuracy of any test question has been read by anyone, and neither judge has seen one.

## Why

Of the first 28 finished questions of the base test only 7 ended with an answer, and on more than half of the 28 the model was stuck in the sense of amendment 5. A paper of this month (DR Tulu 2, arXiv 2612.02821, Table 2) reports 45.8% for the same untrained model on this benchmark, with the same search model and the same 10 results of 180 characters per search. It does not state its sampling settings or its limits.

One of our own choices could explain part of that. Qwen's model card suggests two settings for a model that thinks: temperature 0.6 without a presence penalty for precise tasks, which is the one we sealed, and temperature 1.0 with a presence penalty of 1.5 for general tasks. A cooler setting may make it more likely that a search is repeated. If the other setting removes the repeats by itself, then the training mostly repairs something that a setting could have repaired.

## The control

- The untrained model works through the base test's questions once more, in the same order, with temperature 1.0 and a presence penalty of 1.5. The weights, the browser, the limits, the load control, the request seeds and the number of questions in flight stay the same.
- It starts after the trained test has ended, on the same machine, and only if at least 30 minutes are left before 7.2 running hours. It is stopped at 7.2 running hours. Otherwise it is not run, and we say so.
- The questions that count are the longest unbroken row from the start of the order that have all ended by then. A long question can then not be left out because it is long. The base model, the trained model and the control are compared on exactly those questions.
- Reported: the questions on which each is stuck, the questions each answers, and the questions each gets right by the primary judge. This is exploratory. No sealed test uses it.

## What it cannot show

The trained model is not run with the other setting. The control can weaken the claim that the training was needed. It cannot show which of the two models is better under the other setting.
