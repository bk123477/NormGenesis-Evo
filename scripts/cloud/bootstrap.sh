#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -lt 2 || $# -gt 6 ]]; then echo 'Usage: bash scripts/cloud/bootstrap.sh <displayed-hourly-usd> <runtime-hours> [--pilot] [--model NAME] [--matched]' >&2; exit 2; fi
command -v nvidia-smi >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi A100 || { echo 'A100 GPU required' >&2; exit 1; }
if [[ ! -x .cloud-venv/bin/python ]]; then python3 -m venv --system-site-packages --without-pip .cloud-venv; fi
if ! .cloud-venv/bin/python -m pip --version >/dev/null 2>&1; then
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o .cloud-venv/get-pip.py
  echo 'f4448a01e3ab2914c65f4ca59d4cacba6b2dbde19a483fbac46587f8bbaff424  .cloud-venv/get-pip.py' | sha256sum -c -
  .cloud-venv/bin/python .cloud-venv/get-pip.py
fi
if ! .cloud-venv/bin/python -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  .cloud-venv/bin/python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
fi
.cloud-venv/bin/python -m pip install -r scripts/cloud/requirements.txt
export HF_HOME="$PWD/outputs/cloud-model/hf-cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
module=scripts.cloud.run
args=()
for arg in "${@:3}"; do
  if [[ "$arg" == --matched ]]; then module=scripts.cloud.matched_run; else args+=("$arg"); fi
done
.cloud-venv/bin/python -u -m "$module" --hourly-usd "$1" --runtime-hours "$2" "${args[@]}"
