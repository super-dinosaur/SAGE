#!/usr/bin/env bash
# Generate a scaled Qwen3 DataTree dataset via Alibaba Cloud Bailian / DashScope API,
# run zero-leakage & hallucination checks, and export train/val/test splits across λ.
# Automatically reads DASHSCOPE_API_KEY from SAGE/.env and resumes from SQLite cache if interrupted.
#
# Usage:
#   bash scripts/gen_dashscope_data.sh [N_SCENARIOS=100] [OUT_DIR=runs/qwen3_dashscope_100]
set -euo pipefail

cd "$(dirname "$0")/.."

N_SCENARIOS="${1:-100}"
OUT_DIR="${2:-runs/qwen3_dashscope_${N_SCENARIOS}}"

echo "=== [1/3] Building DataTree (${N_SCENARIOS} scenarios) -> ${OUT_DIR} ==="
python3 run_datagen.py build \
  --config configs/dashscope_qwen3.yaml \
  --n-scenarios "${N_SCENARIOS}" \
  --lams 0.05 0.1 0.2 0.5 \
  --out "${OUT_DIR}"

echo "=== [2/3] Verifying Zero Leakage & Node Completeness ==="
python3 run_datagen.py check --run "${OUT_DIR}"

echo "=== [3/3] Creating Scenario-Stratified Train / Val / Test Splits ==="
python3 run_datagen.py split \
  --run "${OUT_DIR}" \
  --ratios 0.8 0.1 0.1 \
  --lam 0.05 0.1 0.2 0.5

echo "Done! Dataset ready at ${OUT_DIR}/splits/{train,val,test}/"
