#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 2 ]]; then echo 'Usage: bash scripts/review_upgrade/run_world_dataset.sh INSTANCE HOURLY_USD' >&2; exit 2; fi
.venv/bin/python -u -m scripts.review_upgrade.world_suite "$1" "$2" --design dataset
.venv/bin/python -u -m scripts.review_upgrade.world_data_suite --output outputs/review-upgrade/world-dataset-v1
