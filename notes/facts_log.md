# Facts log

Every outside fact this build uses, with where it was read. Paper facts carry their LaTeX file and line once the v2 source is saved under `data/raw/paper_v2/` (Stage 0, step 3). Read dates are Dec 9 2026.

## The student, Qwen3.5-4B (Hugging Face, `Qwen/Qwen3.5-4B`, revision in `notes/downloads.json`)

| Fact | Value | Source |
|---|---|---|
| Layers | 32: `layer_types` repeats 3 `linear_attention` then 1 `full_attention` (`full_attention_interval 4`), so 24 Gated-DeltaNet and 8 full attention | `config.json` |
| Full attention | 16 query heads, 4 KV heads, `head_dim 256`, `attn_output_gate true` | `config.json` |
| Gated-DeltaNet | 16 key heads × 128, 32 value heads × 128, conv kernel 4, `mamba_ssm_dtype float32` | `config.json` |
| Width | hidden 2,560, MLP 9,216, vocab 248,320, tied embeddings, 262,144 positions, 1 MTP layer | `config.json` |
| KV cache per token | 8 × 2 × 4 × 256 × 2 bytes = 32,768 bytes | computed from the config |
| Recurrent state per sequence | 24 × 32 × 128 × 128 × 4 bytes = 48 MiB, plus about 1 MiB of conv state | computed from the config |
| Parameters | about 3.57B non-embedding in the language model, 0.64B embedding, 4.66B with vision and MTP | computed from the config |
| Stop tokens | `eos_token` is `<|im_end|>`, `pad_token` is `<|endoftext|>`; there is no `generation_config.json` (HTTP 404) | `tokenizer_config.json`, the repo listing |
| Qwen's sampling advice | "Thinking mode for general tasks: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0"; "Thinking mode for precise coding tasks (e.g. WebDev): temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0" | `README.md` |
| Licence | Apache-2.0 | model card |

## Prices and machines

| Fact | Value | Source |
|---|---|---|
| A6000 | `RTX-A6000` $0.50/h, `RTX-A6000-spot` $0.40/h | the GPU cloud's price list, Oct 29 2026 |
| Images | the newest image list has R570 / CUDA 12.8 images only, in every region | the GPU cloud's image list |
| Qwen on the API | per request: Qwen3.8-27B 0.2, Qwen3.8-Flash-Next 0.2, Qwen3.7-Max 0.5; "Billing is per request, not per token. Empty responses may still be charged." | the API's own list of models and prices |
| Claude | Haiku 5.5 $0.10 / $0.50, Sonnet 5.5 $2 / $10 per million input / output tokens; Batch at half price | the claude-api skill |

## Serving software

| Fact | Value | Source |
|---|---|---|
| vLLM 0.32.0 hybrid cache | `mamba_cache_mode` "align" is the default with prefix caching: "only cache the mamba state of the last token of each scheduler step and when the token is at position i * block_size"; `prefix_cache_retention_interval` default 0 "retains only semantic checkpoints, including the latest replay boundary and shared-prefix junctions" | `vllm/config/cache.py` at tag v0.32.0 |
| vLLM wheels | 0.32.0 ships `+cu129`; 0.34.0 and 0.35.0 ship no CUDA 12.9 wheel; 0.35.0's default build is CUDA 13.2.1 | GitHub release assets, wheels.vllm.ai index, v0.35.0 notes |

## Grading

| Fact | Value | Source |
|---|---|---|
| Grader text | identical in OpenAI simple-evals `browsecomp_eval.py` (MIT, "Copyright (c) 2024 OpenAI") and OpenResearcher `eval.py`: 1,290 characters after `.strip()`, sha256 prefix `0f0023ee579b8c13` | both files under `data/raw/` |

## The released trajectories (`OpenResearcher/OpenResearcher-Dataset`)

| Fact | Value | Source |
|---|---|---|
| Files | 16 configs `seed_42` to `seed_57`, split `train`; seed 42 is 3 parquet files (440 MB), seed 43 is 3 files (456 MB) | Hugging Face API |
| Encoding | clean UTF-8: row 0 of seed 42 holds 1,089 `【` and no `ã€`; its gold answer is `\boxed{Hawthorn}` | viewer API, rows 0 to 11 |
| Message fields | `role`, `channel`, `recipient`, `content_type`, `name`, plus per-message `reasoning_effort`, `model_identity`, `knowledge_cutoff`, `conversation_start_date`, `tools` | viewer API, row 0 |
| Wrong-channel calls | row 11 of seed 42 holds 2 messages with `channel browser.open` and `recipient assistant<|channel|>analysis` | viewer API |

## The same untrained model in another study (DR Tulu 2, arXiv 2612.02821v1, read in full Dec 10 2026 through a web reader)

| Fact | Value | Source |
|---|---|---|
| Untrained Qwen3.5-4B on BrowseComp-Plus | 45.8% with Qwen3-Embedding-8B, 24.9% with BM25 | Table 2 and section 6.2: "the untrained Qwen3.5-4B reaches 45.8% on BrowseComp-Plus, against 24.9% with BM25." |
| Searches per question in that run | 39.0 with the embedding model, 51.2 with BM25 | Table 2, same row |
| What a search shows | "we return 10 results per search and show the first 180 characters as preview" (the benchmark's default is 5 results of 512 tokens) | Appendix A |
| Tools | training: search and a terminal that "reads full documents from the corpus"; the tool list of the evaluation of the untrained model is not stated | section 4.2 |
| Limits, sampling settings, judge for this benchmark | not stated | whole paper |
| Questions | all 830 | Appendix A, Table 3 |
