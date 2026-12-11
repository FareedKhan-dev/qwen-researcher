# Third-party notices

## Shipped in this repository

- **OpenAI simple-evals** (MIT, Copyright (c) 2024 OpenAI). The grader template in `qrkit/judge.py` (`GRADER_TEMPLATE`) is
  the BrowseComp template of `browsecomp_eval.py`, word for word. The file itself is in `third_party/simple_evals/`, and the
  licence in `third_party/simple-evals-LICENSE`.

## Used, not shipped

| What | Licence | How it is used |
|---|---|---|
| BrowseComp-Plus queries and corpus (Tevatron) | MIT | the test. Its questions and answers are encrypted with a canary, and no plaintext of them is in this repository |
| OpenResearcher-Dataset | MIT, with questions from MiroVerse under CC-BY-NC-4.0 | the training lessons. Not shipped, and the trained weights are not released |
| OpenResearcher-Corpus | ODC-BY | the closed web of the Qwen teacher demo |
| OpenResearcher-Eval-Logs | as published by the authors | OpenResearcher-30B's answers, graded by our judges |
| Qwen3.5-4B, Qwen3.5-0.8B, Qwen3-Embedding-8B | Apache-2.0 | the student, the rehearsal model, the search model |
| gpt-oss | Apache-2.0 | a dependency: the browser's page layout |
| OpenResearcher's code (TIGER-AI-Lab) | none given | read to understand the method. No line of it is copied here |
