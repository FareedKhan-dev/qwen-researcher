# runs/

The study's results that hold only ids, booleans and numbers. The scripts write much more here: the models'
conversations, notes on pages, the cache of model answers and the decrypted benchmark items. All of that quotes
BrowseComp-Plus, whose authors ask that it stay out of training data, so none of it is published.

| File | What it holds |
|---|---|
| `judge/test.json` | both judges' labels on the sealed test, per system and question id |
| `judge/fresh.json` | the labels on amendment 8's fresh questions |
| `judge/more.json` | the labels on amendment 9's questions |
| `judge/calibration.json` | both judges against GPT-4.1 on 300 published answers |
| `judge/adjudicated.json` | the two disputes of the sealed test |
| `judge/rule_audit.json` | the training filter's answer rule against the judge, on training rows |
| `analysis/main.json` | H1 to H5 and the sealed test's other rows |
| `vm/reading/runs_eval/` | the reader test, the planner test and the depth test of the second harness |
| `vm/reading2/runs_eval/fresh_analysis.json`, `fresh_gap.json` | H8 and H9, and where the fresh answers were lost |
| `vm/reading3/runs_eval/more_analysis.json` | H10 with both judges, and the pooled numbers |
| `vm/*/runs_eval/*/settings.json` | the harness settings each fresh test ran with |
| `data/*.json` | measurements on stored records: the training funnel, the snippet match, repeated searches, previews, first sight |
| `chain/plan.json`, `chain/plan_more.json` | the session plans whose hashes amendments 8 and 9 sealed |
| `gpu/ledger.jsonl` | when each rented machine was created and deleted, and its price per hour |
