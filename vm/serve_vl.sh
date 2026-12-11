#!/usr/bin/env bash
# vm/serve_vl.sh NAME MODEL [FRAC]: vLLM for a vision-language checkpoint used as text only (no image or
# video inputs, so the vision tower is never profiled or run). Same flags as gpu_ctl.py's SERVE_FLAGS.
name=$1; model=$2; frac=${3:-0.60}
exec vllm serve "$model" --served-model-name "$name" --gpu-memory-utilization "$frac" \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --host 127.0.0.1 --port 8000 --max-model-len 131072 --max-num-seqs 16 --enable-prefix-caching \
  --enable-prompt-tokens-details --generation-config vllm --seed 0 --dtype bfloat16
