#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -lt 3 || $# -gt 4 ]]; then echo 'Usage: bootstrap.sh RATE HOURS MODEL [--pilot]' >&2; exit 2; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi A100 || { echo 'A100 required' >&2; exit 1; }
old_env=/home/ubuntu/workspace/nge-evo/nge-bundle-v1/.cloud-venv
[[ -x "$old_env/bin/python" ]] || { echo 'Original cloud environment missing; preserve the previous workspace.' >&2; exit 1; }
if [[ ! -x .extra-venv/bin/python ]]; then python3 -m venv --system-site-packages --without-pip .extra-venv; fi
old_site=$($old_env/bin/python -c 'import site; print(site.getsitepackages()[0])')
export PYTHONPATH="$old_site"
.extra-venv/bin/python -m pip install --no-deps 'bitsandbytes==0.49.2'
export HF_HOME="$PWD/outputs/extra-model/hf-cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
.extra-venv/bin/python -u -m scripts.extra.worker --hourly-usd "$1" --runtime-hours "$2" --model "$3" "${@:4}"
