#!/usr/bin/env bash
# One-time setup on the GPU machine. Creates VOA_gpu/.venv, installs PyTorch, the CPU reference
# (../VOA_SelfAdaptive) and this package, then runs `voa-gpu doctor`.
#
#   scripts/setup_env.sh                  # PyTorch default wheel (Linux: CUDA 12.x runtime bundled)
#   TORCH_INDEX=cu118 scripts/setup_env.sh  # older NVIDIA driver: pick the wheel for its CUDA version
#   TORCH_INDEX=cpu   scripts/setup_env.sh  # no GPU
#   PYTHON=python3.11 scripts/setup_env.sh  # choose the interpreter (>= 3.9)
#
# Only the NVIDIA driver is needed on the machine: the CUDA runtime comes inside the torch wheel.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
cd "$HERE"

if [ ! -d ../VOA_SelfAdaptive ]; then
  echo "error: ../VOA_SelfAdaptive (the CPU reference) not found next to VOA_gpu; clone the whole repository" >&2
  exit 1
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  echo "warning: nvidia-smi not found; the GPU will not be used unless the driver is installed" >&2
fi

"$PY" -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then
  pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_INDEX}"
else
  pip install torch
fi
pip install -e ../VOA_SelfAdaptive
pip install -e ".[dev]"

python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| GPU available', torch.cuda.is_available())"
voa-gpu doctor
echo
echo "Next: source .venv/bin/activate && pytest   (runs the CUDA tests too)"
echo "      scripts/run_paper_experiments.sh"
