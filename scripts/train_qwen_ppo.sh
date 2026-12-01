#!/usr/bin/env bash
#SBATCH --job-name=SAGE-Qwen-PPO
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=12:00:00
#
# Production SFT Warm-Start + Offline Counterfactual Tree-PPO (+ optional Online Rollout-PPO) on GPU.
# Works both directly (`bash scripts/train_qwen_ppo.sh`) and via Slurm (`sbatch scripts/train_qwen_ppo.sh`).
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_DIR="${RUN_DIR:-runs/qwen3_dashscope_80}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-8B}"
LAM="${LAM:-0.05}"
OUT_DIR="${OUT_DIR:-checkpoints}"
RUN_ONLINE="${RUN_ONLINE:-0}"   # Set RUN_ONLINE=1 (with SILICONFLOW_API_KEY or local vLLM) to add Stage 3 Online PPO

echo "=== [1/3] SFT Warm-Start (${MODEL_NAME}, lam=${LAM}) ==="
python3 run_train.py \
  --config configs/train/qwen_sft.yaml \
  --run-dir "${RUN_DIR}" \
  --model "${MODEL_NAME}" \
  --lam "${LAM}" \
  --output "${OUT_DIR}" \
  --name "qwen_sft_lam${LAM}" \
  --no-eval

echo "=== [2/3] Offline Counterfactual Tree-PPO (init from SFT) ==="
python3 run_train.py \
  --config configs/train/qwen_ppo_tree.yaml \
  --run-dir "${RUN_DIR}" \
  --model "${MODEL_NAME}" \
  --lam "${LAM}" \
  --init-from "${OUT_DIR}/qwen_sft_lam${LAM}/best" \
  --output "${OUT_DIR}" \
  --name "qwen_tree_ppo_lam${LAM}" \
  --no-eval

FINAL_CKPT="${OUT_DIR}/qwen_tree_ppo_lam${LAM}/best"

if [[ "${RUN_ONLINE}" == "1" ]]; then
  echo "=== [2b/3] Online Rollout-PPO in VecCommEnv ==="
  python3 run_train.py \
    --config configs/train/qwen_ppo_online.yaml \
    --run-dir "${RUN_DIR}" \
    --model "${MODEL_NAME}" \
    --lam "${LAM}" \
    --init-from "${FINAL_CKPT}" \
    --output "${OUT_DIR}" \
    --name "qwen_online_ppo_lam${LAM}"
  FINAL_CKPT="${OUT_DIR}/qwen_online_ppo_lam${LAM}/best"
fi

echo "=== [3/3] Evaluation & Pareto Sweep -> ${FINAL_CKPT} ==="
python3 run_eval.py \
  --config configs/train/qwen_ppo_tree.yaml \
  --checkpoint "${FINAL_CKPT}" \
  --run-dir "${RUN_DIR}" \
  --lam "${LAM}" \
  --out "${FINAL_CKPT}/../eval" \
  --lams 0.0 0.05 0.1 0.2 0.5 1.0
