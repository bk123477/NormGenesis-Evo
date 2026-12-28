#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
printf '%s\n' '[전체 6/8] AI judge 비교 재개 (완료 판정 재사용)'
.venv/bin/python -u -m scripts.review_upgrade.world_judge_suite
printf '%s\n' '[전체 7/8] 사회 probe 행동 AI 판정'
.venv/bin/python -u -m scripts.review_upgrade.world_behavior_suite
printf '%s\n' '[전체 8/8] 자동 결과 종합 및 검증'
.venv/bin/python -u -m scripts.review_upgrade.world_report
