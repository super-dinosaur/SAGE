#!/usr/bin/env bash
#SBATCH --job-name=SAGE-Qwen-DPO
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=08:00:00
#
# Production SFT Warm-Start + DPO Training + Pareto Evaluation on GPU.
# Works both directly (`bash scripts/train_qwen_dpo.sh`) and via Slurm (`sbatch scripts/train_qwen_dpo.sh`).
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_DIR="${RUN_DIR:-runs/qwen3_dashscope_80}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-8B}"
LAM="${LAM:-0.05}"
OUT_DIR="${OUT_DIR:-checkpoints}"

echo "=== [1/3] SFT Warm-Start (${MODEL_NAME}, lam=${LAM}) ==="
python3 run_train.py \
  --config configs/train/qwen_sft.yaml \
  --run-dir "${RUN_DIR}" \
  --model "${MODEL_NAME}" \
  --lam "${LAM}" \
  --output "${OUT_DIR}" \
  --name "qwen_sft_lam${LAM}" \
  --no-eval

echo "=== [2/3] DPO Preference Optimization (init from SFT) ==="
python3 run_train.py \
  --config configs/train/qwen_dpo.yaml \
  --run-dir "${RUN_DIR}" \
  --model "${MODEL_NAME}" \
  --lam "${LAM}" \
  --init-from "${OUT_DIR}/qwen_sft_lam${LAM}/best" \
  --output "${OUT_DIR}" \
  --name "qwen_dpo_lam${LAM}" \
  --no-eval

echo "=== [3/3] Counterfactual DataTree Pareto Evaluation ==="
python3 run_eval.py \
  --config configs/train/qwen_dpo.yaml \
  --checkpoint "${OUT_DIR}/qwen_dpo_lam${LAM}/best" \
  --run-dir "${RUN_DIR}" \
  --lam "${LAM}" \
  --out "${OUT_DIR}/qwen_dpo_lam${LAM}/eval" \
  --lams 0.0 0.05 0.1 0.2 0.5 1.0
