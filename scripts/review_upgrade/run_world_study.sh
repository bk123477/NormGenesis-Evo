#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 2 ]]; then echo 'Usage: bash scripts/review_upgrade/run_world_study.sh INSTANCE HOURLY_USD' >&2; exit 2; fi
printf '%s\n' '[사전 점검] 기존 백업·설정·추정 예산 확인 (GPU 시작 전)'
.venv/bin/python -u -m scripts.review_upgrade.preflight
printf '%s\n' '[전체 1/8] 세계 생성: 각 세계 백업 검증 후 다음 단계'
.venv/bin/python -u -m scripts.review_upgrade.world_batch_suite "$1" "$2"
printf '%s\n' '[전체 2/8] 독립 분리 검사와 학습 데이터 동결'
.venv/bin/python -u -m scripts.review_upgrade.world_data_suite --output outputs/review-upgrade/world-dataset-v1
printf '%s\n' '[전체 3/8] 독립 세계 단위 상태 및 접촉 분석'
.venv/bin/python -u -m scripts.review_upgrade.world_analysis_suite --output outputs/review-upgrade/world-analysis-v1
printf '%s\n' '[전체 4/8] 학습 및 각 묶음 백업 검증'
.venv/bin/python -u -m scripts.review_upgrade.world_train_suite "$1" "$2"
printf '%s\n' '[전체 5/8] AI 작성 문항에 대한 추론·검색 진단 및 백업 검증'
.venv/bin/python -u -m scripts.review_upgrade.world_eval_suite "$1" "$2"
printf '%s\n' '[전체 6/8] AI judge 비교 및 로컬 결과 검증 (공통 API 예산 사용)'
.venv/bin/python -u -m scripts.review_upgrade.world_judge_suite
printf '%s\n' '[전체 7/8] 사회 probe 행동 AI 판정 (공통 API 예산 사용)'
.venv/bin/python -u -m scripts.review_upgrade.world_behavior_suite
printf '%s\n' '[전체 8/8] 자동 결과 종합 및 로컬 보고서 검증'
.venv/bin/python -u -m scripts.review_upgrade.world_report
printf '%s\n' '자동 연구 단계 완료. 실제 사람 평가와 인구 대표성 평가는 별도입니다.'
