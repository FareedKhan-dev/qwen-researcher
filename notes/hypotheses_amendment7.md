# Amendment 7 to the sealed protocol (Dec 10 2026)

Written and hashed (`notes/hypotheses_amendment7.sha256`) while the trained test was running. It adds one exploratory measurement. It changes nothing in the sealed comparison between the base model and the trained model. No final answer, verdict or accuracy of any test question has been read by anyone, and neither judge has seen one.

## What was seen

Counts only. The base model ended 26 of its 34 questions without an answer. Of the trained model's first 9 finished questions 7 ended without one, most of them at the limit of 100 turns. The sealed rule counts such a question as wrong, for both models. With this many of them, H1 mostly compares how often each model stops in time. It says little about what each model had found out by then.

## The measurement

- For every question that a model ended without an answer, the same model writes one last turn. The conversation is its own record, token for token, up to the point where it was about to write. The turn is begun for it with the sentence "I have no calls left, so I answer now with what I have read." Then the thinking is closed and the answer format is started with the word "Explanation:". The model writes the rest, at most 2,048 tokens, with the sealed sampling setting.
- If a conversation leaves no room for that, whole turns are removed from its end until it does.
- A question that was answered in the test keeps its answer.
- Both models go through the same script (`vm/final_answers.py`) on the machine that ran the test. This happens after the trained test and before the control of amendment 6, because it needs the trained model's server while it is up. The control keeps its own rule of 30 minutes left before 7.2 running hours.
- Both judges grade the last answers in the same shuffled batch as the answers of the test.
- Reported: how many of the N questions each model gets right with its last answers included, the paired difference with its 95% interval, and McNemar's exact p, two-sided. We make no prediction. This is exploratory, beside H1 and never in its place.
