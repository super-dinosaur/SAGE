#!/usr/bin/env bash
# End-to-end offline pipeline verification (DataTree -> Split -> SFT -> DPO -> Tree-PPO -> Online-PPO -> Eval).
# Runs in ~3-5 seconds on CPU with zero API keys.
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_DIR="${1:-runs/mock_demo}"
CKPT_DIR="${2:-checkpoints/mock_demo}"

echo "=== [1/6] Building Mock DataTree -> ${RUN_DIR} ==="
python3 -m commtree build --config configs/mock.yaml --out "${RUN_DIR}"
python3 -m commtree check --run "${RUN_DIR}"
python3 -m commtree split --run "${RUN_DIR}" --ratios 0.7 0.15 0.15 --lam 0.05 0.2

echo "=== [2/6] Stage 1: SFT Warm-Start ==="
python3 run_train.py --config configs/train/mock_sft.yaml --run-dir "${RUN_DIR}" --output "${CKPT_DIR}" --name sft

echo "=== [3/6] Stage 2A: DPO (initialized from SFT) ==="
python3 run_train.py --config configs/train/mock_dpo.yaml --run-dir "${RUN_DIR}" --output "${CKPT_DIR}" --name dpo \
  --init-from "${CKPT_DIR}/sft/best"

echo "=== [4/6] Stage 2B: Offline Counterfactual Tree-PPO (initialized from SFT) ==="
python3 run_train.py --config configs/train/mock_ppo_tree.yaml --run-dir "${RUN_DIR}" --output "${CKPT_DIR}" --name tree_ppo \
  --init-from "${CKPT_DIR}/sft/best"

echo "=== [5/6] Stage 3: Online Rollout-PPO in VecCommEnv (initialized from Tree-PPO) ==="
python3 run_train.py --config configs/train/mock_ppo_online.yaml --run-dir "${RUN_DIR}" --output "${CKPT_DIR}" --name online_ppo \
  --init-from "${CKPT_DIR}/tree_ppo/best"

echo "=== [6/6] Multi-Lambda Pareto Sweep Evaluation ==="
python3 run_eval.py --config configs/train/mock_ppo_online.yaml \
  --checkpoint "${CKPT_DIR}/online_ppo/best" \
  --run-dir "${RUN_DIR}" \
  --out "${CKPT_DIR}/pareto_eval" \
  --lams 0.0 0.05 0.1 0.2 0.5 1.0

echo "Done! Reports saved to ${CKPT_DIR}/pareto_eval/eval_report.md"
