#!/usr/bin/env bash
# Comprehensive Overnight Training Suite for SAGE on Local NVIDIA A100 40GB GPU.
# Logs all runs, key variables, action distributions, and Pareto tables to W&B project "SAGE".
#
# Suite Plan:
#   Phase 1 (λ = 0.05, μ = 0.01 — Core Benchmark):
#     1. qwen3_8b_sft_lam0.05               (SFT Warm-Start)
#     2. qwen3_8b_dpo_lam0.05               (DPO from SFT)
#     3. qwen3_8b_ipo_lam0.05               (IPO Ablation from SFT)
#     4. qwen3_8b_tree_ppo_lam0.05          (Counterfactual All-Action Tree-PPO from SFT)
#     5. qwen3_8b_online_ppo_lam0.05        (Online Multi-Step VecCommEnv GRPO-PPO from Tree-PPO)
#   Phase 2 (λ = 0.20 & λ = 0.50 — Trained Communication-Cost Pareto Frontier):
#     6-8.   SFT -> DPO & Tree-PPO & Online-PPO at λ = 0.20
#     9-11.  SFT -> DPO & Tree-PPO & Online-PPO at λ = 0.50
#   Phase 3 (Round-2 Iterative On-Policy DataTree + Tree-PPO at λ = 0.05):
#     12. Collect on-policy Round-2 DataTree using trained Qwen3-8B policy on A100 + DashScope B/C
#     13. Train qwen3_8b_round2_tree_ppo_lam0.05
set -uo pipefail
trap '' HUP

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

LOG_DIR="/media/volume/sxu1/jianqi/sage_checkpoints"
if [[ -d "${LOG_DIR}" ]]; then
  LOG_FILE="${LOG_DIR}/overnight_train.log"
  echo "$$" > "${LOG_DIR}/overnight_train.pid"
  ln -sf "${LOG_FILE}" "${REPO_ROOT}/overnight_train.log"
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi

PYTHON_BIN="${PYTHON_BIN:-/media/volume/sxu1/jianqi/sage_venv/bin/python}"
export HF_HOME="${HF_HOME:-/media/volume/sxu1/jianqi/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Load DASHSCOPE_API_KEY and WANDB_API_KEY / WANDB_PROJECT=SAGE from .env
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi
export WANDB_PROJECT="SAGE"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-8B}"
RUN_DIR="${RUN_DIR:-runs/qwen3_dashscope_80}"
OUT_DIR="${OUT_DIR:-checkpoints}"

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"
}

run_stage() {
  local desc="$1"
  shift
  log ">>> START: ${desc}"
  if "$@"; then
    log "<<< DONE : ${desc}"
    return 0
  else
    local rc=$?
    log "!!! FAILED (exit=${rc}): ${desc} — continuing overnight suite"
    return ${rc}
  fi
}

log "======================================================================"
log "Starting SAGE Overnight Full Training Suite on $(hostname)"
log "Python: ${PYTHON_BIN} | Model: ${MODEL_NAME} | Dataset: ${RUN_DIR}"
log "W&B Project: ${WANDB_PROJECT} | HF_HOME: ${HF_HOME}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
log "======================================================================"

# ==============================================================================
# PHASE 1: Core Benchmark at λ = 0.05, μ = 0.01 (SFT, DPO, IPO, Tree-PPO, Online-PPO)
# ==============================================================================
LAM="0.05"

run_stage "Phase 1.1: SFT Warm-Start (λ=${LAM})" \
  "${PYTHON_BIN}" run_train.py \
    --config configs/train/qwen_sft.yaml \
    --run-dir "${RUN_DIR}" \
    --model "${MODEL_NAME}" \
    --lam "${LAM}" \
    --epochs 6 \
    --lr 0.0001 \
    --output "${OUT_DIR}" \
    --name "qwen3_8b_sft_lam${LAM}" \
    --wandb

SFT_005="${OUT_DIR}/qwen3_8b_sft_lam${LAM}/best"

run_stage "Phase 1.2: DPO Preference Optimization (λ=${LAM}, init=SFT)" \
  "${PYTHON_BIN}" run_train.py \
    --config configs/train/qwen_dpo.yaml \
    --run-dir "${RUN_DIR}" \
    --model "${MODEL_NAME}" \
    --lam "${LAM}" \
    --epochs 6 \
    --lr 0.00005 \
    --init-from "${SFT_005}" \
    --output "${OUT_DIR}" \
    --name "qwen3_8b_dpo_lam${LAM}" \
    --wandb

run_stage "Phase 1.3: IPO Preference Optimization Ablation (λ=${LAM}, init=SFT)" \
  "${PYTHON_BIN}" run_train.py \
    --config configs/train/qwen_dpo.yaml \
    --algo ipo \
    --run-dir "${RUN_DIR}" \
    --model "${MODEL_NAME}" \
    --lam "${LAM}" \
    --epochs 6 \
    --lr 0.00005 \
    --init-from "${SFT_005}" \
    --output "${OUT_DIR}" \
    --name "qwen3_8b_ipo_lam${LAM}" \
    --wandb

run_stage "Phase 1.4: Counterfactual All-Action Tree-PPO (λ=${LAM}, init=SFT)" \
  "${PYTHON_BIN}" run_train.py \
    --config configs/train/qwen_ppo_tree.yaml \
    --run-dir "${RUN_DIR}" \
    --model "${MODEL_NAME}" \
    --lam "${LAM}" \
    --epochs 8 \
    --lr 0.00003 \
    --init-from "${SFT_005}" \
    --output "${OUT_DIR}" \
    --name "qwen3_8b_tree_ppo_lam${LAM}" \
    --wandb

TPPO_005="${OUT_DIR}/qwen3_8b_tree_ppo_lam${LAM}/best"

run_stage "Phase 1.5: Online VecCommEnv Rollout-PPO GRPO (λ=${LAM}, init=Tree-PPO)" \
  "${PYTHON_BIN}" run_train.py \
    --config configs/train/qwen_ppo_online.yaml \
    --run-dir "${RUN_DIR}" \
    --model "${MODEL_NAME}" \
    --lam "${LAM}" \
    --epochs 12 \
    --lr 0.00002 \
    --init-from "${TPPO_005}" \
    --output "${OUT_DIR}" \
    --name "qwen3_8b_online_ppo_lam${LAM}" \
    --wandb

# ==============================================================================
# PHASE 2: Trained Pareto Frontier Across Higher Communication Penalties (λ = 0.2, 0.5)
# ==============================================================================
for PLAM in 0.2 0.5; do
  run_stage "Phase 2: SFT Warm-Start (λ=${PLAM})" \
    "${PYTHON_BIN}" run_train.py \
      --config configs/train/qwen_sft.yaml \
      --run-dir "${RUN_DIR}" \
      --model "${MODEL_NAME}" \
      --lam "${PLAM}" \
      --epochs 5 \
      --lr 0.0001 \
      --output "${OUT_DIR}" \
      --name "qwen3_8b_sft_lam${PLAM}" \
      --wandb

  SFT_P="${OUT_DIR}/qwen3_8b_sft_lam${PLAM}/best"

  run_stage "Phase 2: DPO Preference Optimization (λ=${PLAM}, init=SFT)" \
    "${PYTHON_BIN}" run_train.py \
      --config configs/train/qwen_dpo.yaml \
      --run-dir "${RUN_DIR}" \
      --model "${MODEL_NAME}" \
      --lam "${PLAM}" \
      --epochs 6 \
      --lr 0.00005 \
      --init-from "${SFT_P}" \
      --output "${OUT_DIR}" \
      --name "qwen3_8b_dpo_lam${PLAM}" \
      --wandb

  run_stage "Phase 2: Counterfactual Tree-PPO (λ=${PLAM}, init=SFT)" \
    "${PYTHON_BIN}" run_train.py \
      --config configs/train/qwen_ppo_tree.yaml \
      --run-dir "${RUN_DIR}" \
      --model "${MODEL_NAME}" \
      --lam "${PLAM}" \
      --epochs 8 \
      --lr 0.00003 \
      --init-from "${SFT_P}" \
      --output "${OUT_DIR}" \
      --name "qwen3_8b_tree_ppo_lam${PLAM}" \
      --wandb

  run_stage "Phase 2: Online Rollout-PPO GRPO (λ=${PLAM}, init=Tree-PPO)" \
    "${PYTHON_BIN}" run_train.py \
      --config configs/train/qwen_ppo_online.yaml \
      --run-dir "${RUN_DIR}" \
      --model "${MODEL_NAME}" \
      --lam "${PLAM}" \
      --epochs 10 \
      --lr 0.00002 \
      --init-from "${OUT_DIR}/qwen3_8b_tree_ppo_lam${PLAM}/best" \
      --output "${OUT_DIR}" \
      --name "qwen3_8b_online_ppo_lam${PLAM}" \
      --wandb
done

# ==============================================================================
# PHASE 3: Iterative Round-2 On-Policy DataTree Expansion + Tree-PPO (λ = 0.05)
# ==============================================================================
BEST_R1="${OUT_DIR}/qwen3_8b_online_ppo_lam0.05/best"
if [[ ! -d "${BEST_R1}" ]]; then
  BEST_R1="${TPPO_005}"
fi

if [[ -d "${BEST_R1}" ]]; then
  cat > configs/dashscope_qwen3_round2.yaml <<YAML
run:
  seed: 100
  n: 2
  m: 3
  K: 6
  k_init: 3
  max_steps: 8
  keep_pruned_scores: true
  dedup_states: true
  max_api_calls: 100000
  behavior_policy: qwen3_8b_round1_policy
  lam_gen: 0.05

exploration: {p_high: 0.85, p_low: 0.25, p_root: 1.0, need_info_threshold: 0.5, max_roots_per_scenario: 2, max_children_per_branch: 1}
scenarios: {file: ${RUN_DIR}/scenarios.jsonl}
pruner: {type: llm, explore_eps: 0.1}

backends:
  default:
    type: openai_compat
    model: qwen-plus
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    api_key_env: DASHSCOPE_API_KEY
    temperature: 0.0
    max_concurrency: 20
    timeout: 90
    max_retries: 6
    logprobs: false
    extra: {enable_thinking: false}
  roles:
    A:
      type: checkpoint
      path: ${BEST_R1}
      deterministic: false
    B: default
    C: default
    pruner: default

cache: runs/cache_dashscope_qwen3_round2.sqlite
cost: {tokenizer: regex}
export: {lam: 0.05}
YAML

  R2_DIR="runs/qwen3_round2_80"
  run_stage "Phase 3.1: Collect On-Policy Round-2 DataTree on A100 + DashScope" \
    "${PYTHON_BIN}" run_datagen.py build --config configs/dashscope_qwen3_round2.yaml --lams 0.05 0.2 0.5 --out "${R2_DIR}"

  run_stage "Phase 3.2: Split Round-2 DataTree" \
    "${PYTHON_BIN}" run_datagen.py split --run "${R2_DIR}" --ratios 0.8 0.1 0.1 --lam 0.05 0.2 0.5

  run_stage "Phase 3.3: Round-2 Iterative Tree-PPO (λ=0.05)" \
    "${PYTHON_BIN}" run_train.py \
      --config configs/train/qwen_ppo_tree.yaml \
      --run-dir "${R2_DIR}" \
      --model "${MODEL_NAME}" \
      --lam 0.05 \
      --epochs 8 \
      --lr 0.00002 \
      --init-from "${BEST_R1}" \
      --output "${OUT_DIR}" \
      --name "qwen3_8b_round2_tree_ppo_lam0.05" \
      --wandb
fi

log "======================================================================"
log "ALL OVERNIGHT SAGE TRAINING PHASES COMPLETED!"
log "======================================================================"
