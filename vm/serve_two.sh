#!/usr/bin/env bash
# vm/serve_two.sh: both 4B models on one card, next to the search engine's model. The untrained one reads (port 8000),
# the trained one searches (port 8001). The second starts once the first has measured its memory, so neither counts the
# other's. Ends when both answer with their own names.
# Shares (D36, before its first run; they were 0.33 and 0.31): the reader holds pages of 2,000 tokens and the searcher
# contexts of up to 60,000, so the searcher gets the larger part. On a card with 44.4 GiB, like the A6000 of Dec 10, the
# reader keeps about 2 GiB of KV cache, the searcher about 6.4 GiB, and 16.9 GiB stay free for the search engine's model.
set -u
cd ~/qr
common="--host 127.0.0.1 --enable-prefix-caching --enable-prompt-tokens-details --generation-config vllm --seed 0 --dtype bfloat16"
setsid nohup vllm serve runs/models/base --served-model-name base --port 8000 --gpu-memory-utilization 0.26 --max-model-len 16384 --max-num-seqs 56 $common > logs/serve_reader.log 2>&1 < /dev/null &
for i in $(seq 1 100); do grep -q "GPU KV cache size" logs/serve_reader.log 2>/dev/null && break; sleep 3; done
setsid nohup vllm serve runs/models/trained --served-model-name trained --port 8001 --gpu-memory-utilization 0.36 --max-model-len 65536 --max-num-seqs 16 $common > logs/serve_searcher.log 2>&1 < /dev/null &
for i in $(seq 1 150); do
  a=$(curl -s -m 3 127.0.0.1:8000/v1/models | grep -c '"id":"base"'); b=$(curl -s -m 3 127.0.0.1:8001/v1/models | grep -c '"id":"trained"')
  [ "$a" = 1 ] && [ "$b" = 1 ] && { grep -ho "GPU KV cache size: [0-9,]* tokens" logs/serve_reader.log logs/serve_searcher.log; exit 0; }
  sleep 4
done
tail -n 15 logs/serve_reader.log logs/serve_searcher.log
exit 1
