# SAGE — Selective Multi-Agent Interaction & Communication RL

**SAGE** studies **selective multi-agent interaction**: when an executor agent (`A`) collaborates with specialized teammates (`B`, `C`) holding private or updated information, *when* is it worth interacting with a teammate (`ASK_B` / `ASK_C`) versus acting independently (`NO_COMM`) under explicit communication and latency costs?

The repository provides an end-to-end research codebase combining:
1. **Branching `DataTree` Data Generation & Zero-Call Multi-Objective Export (`commtree/`)**
2. **Modular Preference & Reinforcement Learning Framework (`commtree/learning/`)** modeled after the `Runner` / `Agent` / `Player` / `Platform` architecture of `InterMimic`, supporting **SFT**, **DPO / IPO**, **Offline Counterfactual Tree-PPO**, and **Online Rollout-PPO (`VecCommEnv`, GAE & GRPO)**.

---

## Architecture & Documentation

- **DataTree & Environment Spec**: [docs/DESIGN.md](docs/DESIGN.md)
- **Algorithm Evaluation & RL Design**: [docs/ALGORITHM.md](docs/ALGORITHM.md)

### Problem Setup (Distributed-Fact QA)

Agents **A** (executor), **B** (People Ops), and **C** (Project Office) cooperate on 1-hop and 2-hop organizational QA tasks:
- **Decision Space**: At each step, A chooses `NO_COMM` (free local `LOOKUP` or terminal `ANSWER`), `ASK_B`, or `ASK_C`.
- **Objective**: Maximize programmatic accuracy minus communication and step penalties:
  ```text
  Return = R_task - λ · C_comm - μ · n_steps
  ```
  where `R_task ∈ {0, 1}` and `C_comm = (question_tokens + reply_tokens) / 100`.
- **Non-trivial interaction cues**:
  - `stale_prob`: A's local notes contain outdated `[as of 2019]` facts, requiring A to recognize staleness and verify with a teammate.
  - `cross_owner_prob`: Facts occasionally sit with the non-canonical teammate, requiring multi-step routing adaptation when a teammate replies they do not know.

---

## Repository Structure

```text
SAGE/
├── commtree/
│   ├── task.py, policies.py, pruners.py, datatree.py   # Branching DataTree engine
│   ├── backends.py             # Mock, OpenAI-compatible HTTP, Callable & SQLite response cache
│   ├── export.py, split.py     # Zero-call SFT / DPO / RL exporters & leak-free scenario splits
│   ├── report.py               # Oracle headroom, λ-sweep, leakage checker & viewer.html
│   ├── rl.py                   # CommEnv, lock-step VecCommEnv, step-cost shaping & stratified_batches
│   ├── tasks/                  # Distributed-fact QA environment, prompts, verifier & mock simulator
│   └── learning/               # Modular RL & preference learning framework (InterMimic-style)
│       ├── models.py           # HFDecisionPolicy (HF CausalLM + LoRA + ValueHead), TorchMLP, LinearSoftmax
│       ├── datasets.py         # SFTDataset, DPODataset, TreeRLDataset & GAE/GRPO RolloutBuffer
│       ├── common_agent.py     # Checkpointing (best/last), LR schedules, SIGTERM handler, tree eval
│       ├── sft_agent.py        # Class-balanced / confidence-weighted SFT warm-start trainer
│       ├── dpo_agent.py        # Margin-weighted DPO & IPO trainer with NLL generation anchor
│       ├── ppo_agent.py        # Offline Counterfactual Tree-PPO & Online VecCommEnv Rollout-PPO
│       ├── player.py           # Batched episode evaluator & multi-λ Pareto frontier sweep
│       ├── platforms.py        # JsonlPlatform, WandBPlatform & TensorboardPlatform
│       └── runner.py           # Single-stage & multi-stage pipeline Runner
├── configs/
│   ├── mock.yaml, siliconflow.yaml, siliconflow_qwen3_free.yaml   # Data generation configs
│   └── train/                  # Mock CPU & production Qwen LoRA configs (SFT / DPO / PPO / Pipeline)
├── scripts/
│   ├── run_mock_pipeline.sh    # Fast offline end-to-end data + SFT + DPO + PPO verification
│   ├── train_qwen_dpo.sh       # Local / Slurm GPU launch script for Qwen SFT -> DPO -> Eval
│   └── train_qwen_ppo.sh       # Local / Slurm GPU launch script for Qwen SFT -> Tree/Online-PPO -> Eval
├── runs/                       # Pre-generated Qwen3 pilot datasets (pilot_qwen3, pilot_qwen3_v2)
├── tests/                      # 33 acceptance, leakage, gradient, env & end-to-end learning tests
├── run_train.py                # Top-level training CLI (also `python3 -m commtree train`)
├── run_eval.py                 # Top-level evaluation CLI (also `python3 -m commtree eval`)
├── requirements.txt            # Minimal data-pipeline deps (PyYAML + Python >= 3.10 stdlib)
└── requirements-train.txt      # Full GPU LLM training deps (torch, transformers, peft, accelerate, wandb)
```

---

## Installation

```bash
cd SAGE

# 1. Lightweight data generation & fast feature-policy baselines (CPU)
pip install -r requirements.txt

# 2. Full LLM LoRA / RL training on GPU nodes (Qwen2.5 / Qwen3 / Llama-3)
pip install -r requirements-train.txt
```

---

## Quickstart

### 1. Offline End-to-End Pipeline (CPU, ~5 seconds, No API Key)

Run data generation, leak checking, scenario splitting, SFT warm-start, DPO, Counterfactual Tree-PPO, Online Rollout-PPO, and Pareto evaluation in one command:

```bash
bash scripts/run_mock_pipeline.sh
```

Or step by step:

```bash
# Generate DataTree & scenario-stratified splits
python3 -m commtree build --config configs/mock.yaml --out runs/mock
python3 -m commtree split --run runs/mock --ratios 0.7 0.15 0.15 --lam 0.05 0.2

# Train with SFT, DPO, Counterfactual Tree-PPO, or Online Rollout-PPO
python3 run_train.py --config configs/train/mock_sft.yaml --run-dir runs/mock
python3 run_train.py --config configs/train/mock_dpo.yaml --run-dir runs/mock --init-from checkpoints/mock_sft/best
python3 run_train.py --config configs/train/mock_ppo_tree.yaml --run-dir runs/mock --init-from checkpoints/mock_sft/best
python3 run_train.py --config configs/train/mock_ppo_online.yaml --run-dir runs/mock --init-from checkpoints/mock_tree_ppo/best

# Evaluate checkpoint across λ ∈ {0, 0.05, 0.1, 0.2, 0.5, 1.0}
python3 run_eval.py --config configs/train/mock_ppo_tree.yaml \
  --checkpoint checkpoints/mock_tree_ppo/best --run-dir runs/mock --lams 0 0.05 0.1 0.2 0.5 1.0
```

### 2. Data Generation with Real LLM APIs

```bash
export SILICONFLOW_API_KEY="sk-..."
python3 -m commtree build --config configs/siliconflow.yaml --out runs/qwen25_7b
python3 -m commtree check --run runs/qwen25_7b
python3 -m commtree split --run runs/qwen25_7b --ratios 0.8 0.1 0.1 --lam 0.05 0.2
```

### 3. Production LLM Training on GPU (SFT + DPO / PPO with LoRA)

`HFDecisionPolicy` computes exact multi-token 3-way continuation log-probabilities over `{NO_COMM, ASK_B, ASK_C}`, uses micro-batched gradient accumulation, and reuses the base model via PEFT `disable_adapter()` for $\pi_{\text{ref}}$ and `act` execution (~14–16 GB VRAM in `bfloat16` for 7B/8B models):

```bash
# Option A: SFT Warm-Start -> DPO -> Pareto Evaluation (local GPU or `sbatch scripts/train_qwen_dpo.sh`)
RUN_DIR=runs/pilot_qwen3_v2 MODEL_NAME=Qwen/Qwen3-8B LAM=0.05 bash scripts/train_qwen_dpo.sh

# Option B: SFT Warm-Start -> Counterfactual Tree-PPO (zero external API calls during training!)
RUN_DIR=runs/pilot_qwen3_v2 MODEL_NAME=Qwen/Qwen3-8B LAM=0.05 bash scripts/train_qwen_ppo.sh

# Option C: Add Online Multi-Step Rollout-PPO in VecCommEnv (GRPO or GAE)
export SILICONFLOW_API_KEY="sk-..."
RUN_ONLINE=1 RUN_DIR=runs/pilot_qwen3_v2 MODEL_NAME=Qwen/Qwen3-8B bash scripts/train_qwen_ppo.sh

# Option D: Single-command multi-stage pipeline config + Weights & Biases logging
python3 run_train.py --config configs/train/qwen_pipeline_ppo.yaml --run-dir runs/pilot_qwen3_v2 --wandb
```

### 4. Iterative On-Policy DataTree Collection

Any trained checkpoint can be plugged back into `commtree` as Role `A` (`backends.roles.A: {type: checkpoint, path: checkpoints/.../best}`) to collect fresh on-policy branching trees for iterative RL rounds.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
