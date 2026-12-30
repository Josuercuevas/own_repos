#!/usr/bin/env bash
# One-time setup on any machine of the study (CPU or GPU): creates VOA_gpu/.venv, installs PyTorch
# and this package (all algorithms, references and batched versions), then runs `voa-gpu doctor`.
#
#   scripts/setup_env.sh                    # PyTorch default wheel (Linux: the CUDA runtime is bundled)
#   TORCH_INDEX=cu126 scripts/setup_env.sh  # older NVIDIA driver: pick a wheel whose CUDA version it supports
#   TORCH_INDEX=cpu   scripts/setup_env.sh  # no GPU
#   PYTHON=python3.11 scripts/setup_env.sh  # choose the interpreter (>= 3.9)
#
# Only the NVIDIA driver is needed on the machine: the CUDA runtime comes inside the torch wheel.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
cd "$HERE"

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
pip install -e ".[dev]"

python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| GPU available', torch.cuda.is_available())"
voa-gpu doctor
echo
echo "Next: source .venv/bin/activate && pytest     (all tests, ~1 min; CUDA ones only on a GPU)"
echo "      scripts/run_cpu_reference.sh            (step 1, on a multi-core CPU machine)"
echo "      scripts/run_a100.sh                     (step 2, on the GPU machine)"
echo "      Step by step: docs/REPRODUCING.md"
