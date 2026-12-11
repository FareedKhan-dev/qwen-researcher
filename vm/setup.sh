#!/usr/bin/env bash
# vm/setup.sh: the two environments on the GPU machine, and the downloads, started together.
#
#   venv-serve: vLLM 0.32.0 (CUDA 12.9 build, decision D1) with its own PyTorch, plus what the eval loop and
#               the search environment need (gpt-oss's browser, the dense searcher, our package's deps).
#   venv-train: PyTorch for CUDA 12.9, transformers 5.27.0 (the version every local test ran on), peft, and
#               flash-linear-attention for the Gated DeltaNet kernels.
# The resolved versions of both are written to logs/freeze_*.txt (decision D15). Large files live on the
# ephemeral disk when the VM has one, so the root disk never fills (memo-build D31).
set -euo pipefail
cd ~/qr
mkdir -p logs runs
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

BIG=~/qr
if [ -d /ephemeral ] && [ -w /ephemeral ]; then BIG=/ephemeral/qr; mkdir -p "$BIG"; fi
for d in .hf-home .uv-cache; do
  if [ "$BIG" != ~/qr ] && [ ! -e ~/qr/$d ]; then mkdir -p "$BIG/$d" && ln -s "$BIG/$d" ~/qr/$d; fi
  mkdir -p ~/qr/$d
done
mkdir -p "$BIG/models" && { [ -e ~/qr/runs/models ] || ln -s "$BIG/models" ~/qr/runs/models; }
export UV_CACHE_DIR=~/qr/.uv-cache HF_HOME=~/qr/.hf-home HF_HUB_ENABLE_HF_TRANSFER=0

# downloads run in the background while the environments install. The hf tool is fetched once first, so
# the four downloads do not all build it at the same moment. Each download gets three tries in a subshell
# with set -e off, so its log always ends in its exit code, and the check after `wait` fails setup on any
# download that did not end in "exit 0" (a subshell under set -e would die before writing it).
uv tool run --from "huggingface_hub[cli]" hf --help > /dev/null 2>&1 || true
dl() {
  local name=$1; shift
  ( set +e
    for try in 1 2 3; do
      if uv tool run --from "huggingface_hub[cli]" hf download "$@" >> "logs/dl_$name.log" 2>&1; then
        echo "exit 0" >> "logs/dl_$name.log"; exit 0
      fi
      sleep 20
    done
    echo "exit 1" >> "logs/dl_$name.log" ) &
}
dl student Qwen/Qwen3.5-4B
dl embedder Qwen/Qwen3-Embedding-8B
dl corpus Tevatron/browsecomp-plus-corpus --repo-type dataset --include "data/*"
dl index Tevatron/browsecomp-plus-indexes --repo-type dataset --include "qwen3-embedding-8b/*"

VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
[ -d ~/venv-serve ] || uv venv --python 3.12 ~/venv-serve
uv pip install --python ~/venv-serve/bin/python "$VLLM_WHL" "gpt-oss==0.0.9" regex pyarrow httpx huggingface_hub \
  numpy --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match 2>&1 | tail -3
# torchcodec arrives built for CUDA 13 and stops vLLM from starting on this image (memo-build)
uv pip uninstall --python ~/venv-serve/bin/python torchcodec 2>&1 | tail -1 || true
TORCH=$(~/venv-serve/bin/python -c "import torch; print(torch.__version__.split('+')[0])")

[ -d ~/venv-train ] || uv venv --python 3.12 ~/venv-train
uv pip install --python ~/venv-train/bin/python "torch==$TORCH" --index-url https://download.pytorch.org/whl/cu129 2>&1 | tail -2
# fla first, then transformers pinned after it, so a version bound in fla cannot pull transformers back
uv pip install --python ~/venv-train/bin/python "flash-linear-attention==0.6.1" "fla-core==0.6.1" einops \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match 2>&1 | tail -2
uv pip install --python ~/venv-train/bin/python "transformers==5.27.0" peft numpy safetensors huggingface_hub \
  accelerate regex pyarrow --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match 2>&1 | tail -3
uv pip freeze --python ~/venv-serve/bin/python > logs/freeze_serve.txt
uv pip freeze --python ~/venv-train/bin/python > logs/freeze_train.txt

~/venv-serve/bin/python - <<'EOF'
import importlib.metadata as md, shutil, torch
for p in ("vllm", "torch", "transformers", "gpt-oss", "huggingface-hub"):
    try:
        print(f"serve {p:<16} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"serve {p:<16} not installed")
print("gpu           ", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
total, used, free = shutil.disk_usage("/")
print("root disk free", round(free / 2**30, 1), "GiB of", round(total / 2**30, 1))
EOF
~/venv-train/bin/python - <<'EOF'
import importlib.metadata as md
for p in ("torch", "transformers", "peft", "flash-linear-attention", "triton"):
    try:
        print(f"train {p:<24} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"train {p:<24} not installed")
from transformers import Qwen3_5ForCausalLM  # noqa: F401  the export and training need this
print("train transformers ok")
try:
    import fla.ops.gated_delta_rule  # noqa: F401  the kernel the training gate requires
    print("train fla ok")
except Exception as exc:  # noqa: BLE001  reported now; the training gate stops a run without it
    print("train fla FAILED:", type(exc).__name__, str(exc)[:300])
EOF
wait
for f in logs/dl_*.log; do
  last=$(tail -n 1 "$f")
  echo "$f: $last"
  [ "$last" = "exit 0" ] || { echo "download failed: $f"; exit 1; }
done
du -sh ~/qr/.hf-home ~/venv-serve ~/venv-train 2>/dev/null || true
df -h / "$BIG" | tail -2
