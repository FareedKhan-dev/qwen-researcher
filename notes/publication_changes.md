# Changes made for publication

These files differ from the study's copies. Each change removes a provider's name, a local path, a key's location or
a local time, or lets a test run without the study's downloads. The sha256 the file had in the study is given, so
a hash sealed in an amendment can be checked against it.

| File | sha256 in the study | sha256 here | What changed | Sealed in |
|---|---|---|---|---|
| `qrkit/clients.py` | `2f8a7d31a1b7f2a6` | `9e908b2976ef21b6` | the Qwen key's path is named after what it serves | no |
| `qrkit/config.py` | `63627d51dc5c8923` | `24c5e3045ef36a85` | key paths, the Qwen endpoint and its model namespace come from the environment | no |
| `qrkit/gpu.py` | `3cf1f9d65dc3cc68` | `72f778741cfbeaef` | the GPU cloud's address, region and environment come from the environment, its machine types from a table the reader fills, and its API class is named Cloud | no |
| `scripts/gpu_ctl.py` | `5715fd7ed6fd76e9` | `3f4fd1fe09dbf4ec` | the GPU cloud's API class is named Cloud | no |
| `scripts/gpu_watchdog.py` | `aea57531cfa36395` | `033fc86a0f78c4d4` | the GPU cloud's API class is named Cloud | no |
| `scripts/run_more.py` | `09aeea5df2f1cd55` | `8e48205a1d093d42` | the GPU cloud's API class is named Cloud | hypotheses_amendment9.md |
| `scripts/run_reading.py` | `4f13b5a05fcfc3cd` | `977b32acc1e62d5f` | the GPU cloud's API class is named Cloud | no |
| `scripts/run_vm.py` | `062b59b2114876c0` | `fcd2900500bd7095` | the GPU cloud's API class is named Cloud | no |
| `scripts/stage1.py` | `e540c8b93be6098f` | `4621d90c6af81bdb` | the GPU cloud's API class is named Cloud | no |
| `scripts/wait_stock.py` | `f568e4ad378a6fc5` | `82b735c6e478ab87` | the GPU cloud's API class is named Cloud | no |
| `tests/test_gpu.py` | `19ed1f50c9300128` | `c927b6728d8daf4b` | the machine types of the table | no |
| `tests/test_judge.py` | `4887b408a535e009` | `74d3827c6b47bd10` | simple-evals is read from third_party/, OpenResearcher's template is checked by its recorded sha256 | no |
| `tools/key_scan.py` | `58bf6ebd78f71675` | `05b2dc365c34d901` | the renamed key paths | no |
| `notes/decisions.md` | `e56b3a131c90f4f9` | `ccb66ddda80520e0` | provider names, regions and the laptop's local times (now UTC) | no |
| `notes/facts_log.md` | `516286510fa9c4de` | `cd89b69b6ea69f7a` | local paths of the price and model lists | no |
| `notes/reading_notes.md` | `0933d919d36afd0f` | `b5d04565c30dcc50` | the provider's name | no |
| `runs/gpu/ledger.jsonl` | `de2ed735b45d2071` | `0ea9f60c0149b979` | machine types named generically | no |
