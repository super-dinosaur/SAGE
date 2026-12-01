"""Base trainer class (modeled after InterMimic's ``learning/common_agent.py``).

Handles learning-rate schedules, checkpoint management (``best`` / ``last`` / periodic),
Slurm ``SIGTERM`` graceful saving, structured platform logging, and zero-call counterfactual
tree validation.
"""
from __future__ import annotations

import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import ACTIONS, DEFAULT_MU, write_json
from .models import BaseDecisionPolicy, build_policy
from .platforms import TrainPlatform, build_platform


def compute_scheduled_lr(step: int, total_steps: int, base_lr: float, min_lr: float = 0.0,
                         warmup_steps: int = 0, schedule: str = "cosine") -> float:
    total_steps = max(1, total_steps)
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return base_lr
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    if schedule == "linear":
        return min_lr + (base_lr - min_lr) * (1.0 - prog)
    if schedule == "cosine":
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
    raise ValueError(f"unknown lr schedule {schedule!r}")


def evaluate_policy_on_tree(policy: BaseDecisionPolicy, rl_rows: list[dict]) -> dict[str, float]:
    """Zero-call counterfactual evaluation on ``rl_lam*.jsonl`` states (IPW-weighted).

    Computes both stochastic policy value ``E_{a ~ pi}[Q(s, a)]`` and greedy ``Q(s, argmax_a pi(a|s))``,
    alongside action selection rates and oracle/never-ask baselines on the exact same states.
    """
    complete = [r for r in rl_rows if r.get("siblings_complete", False)]
    target_rows = complete if complete else rl_rows
    if not target_rows:
        return {}

    prompts = [r["prompt"] if "prompt" in r else r["policy_messages"] for r in target_rows]
    lps = policy.predict_log_probs(prompts)
    probs = np.exp(lps)

    tot_w = 0.0
    exp_val, greedy_val, oracle_val, never_val = 0.0, 0.0, 0.0, 0.0
    oracle_match = 0.0
    act_counts = np.zeros(3, dtype=np.float64)
    prob_sums = np.zeros(3, dtype=np.float64)
    ent_sum = 0.0
    by_stype: dict[str, list[tuple[float, float]]] = {}

    for i, r in enumerate(target_rows):
        w = float(r.get("importance_weight", 1.0 / max(1e-6, float(r.get("sample_prob", 1.0)))))
        if "q_values" in r:
            q_vec = np.array(r["q_values"], dtype=np.float64)
        else:
            acts = r["actions"]
            q_vec = np.array([float(acts[a]["Q"]) if a in acts else -1e9 for a in ACTIONS], dtype=np.float64)
        p_vec = probs[i].astype(np.float64)
        lp_vec = lps[i].astype(np.float64)
        g_idx = int(np.argmax(lp_vec))
        best_q = float(np.max(q_vec))
        # Oracle tie-break matches commtree.export._ranked
        oracle_idx = min([k for k in range(3) if abs(q_vec[k] - best_q) <= 1e-9])

        ev_i = float(np.sum(p_vec * q_vec))
        gv_i = float(q_vec[g_idx])
        exp_val += w * ev_i
        greedy_val += w * gv_i
        oracle_val += w * best_q
        never_val += w * float(q_vec[0])
        if g_idx == oracle_idx:
            oracle_match += w
        act_counts[g_idx] += w
        prob_sums += w * p_vec
        ent_sum += w * float(-np.sum(p_vec * lp_vec))
        stype = r.get("scenario_type", "")
        if stype:
            by_stype.setdefault(stype, []).append((w, gv_i))
        tot_w += w

    tot_w = max(tot_w, 1e-9)
    ev_mean = exp_val / tot_w
    gv_mean = greedy_val / tot_w
    ov_mean = oracle_val / tot_w
    nv_mean = never_val / tot_w
    stype_metrics = {
        f"value_{st}": round(sum(w * v for w, v in pairs) / max(1e-9, sum(w for w, _ in pairs)), 5)
        for st, pairs in sorted(by_stype.items())
    }
    return {
        "expected_value": round(ev_mean, 5),
        "greedy_value": round(gv_mean, 5),
        "oracle_value": round(ov_mean, 5),
        "never_ask_value": round(nv_mean, 5),
        "headroom_vs_never_ask": round(gv_mean - nv_mean, 5),
        "oracle_gap": round(ov_mean - gv_mean, 5),
        "oracle_acc": round(oracle_match / tot_w, 4),
        "policy_entropy": round(ent_sum / tot_w, 5),
        "rate_NO_COMM": round(float(act_counts[0]) / tot_w, 4),
        "rate_ASK_B": round(float(act_counts[1]) / tot_w, 4),
        "rate_ASK_C": round(float(act_counts[2]) / tot_w, 4),
        "prob_NO_COMM": round(float(prob_sums[0]) / tot_w, 4),
        "prob_ASK_B": round(float(prob_sums[1]) / tot_w, 4),
        "prob_ASK_C": round(float(prob_sums[2]) / tot_w, 4),
        **stype_metrics,
        "n_states": len(target_rows),
    }


class CommonCommAgent:
    """Base trainer shared by ``SFTAgent``, ``DPOAgent``, and ``PPOAgent``."""

    algo_name: str = "common"

    def __init__(self, cfg: dict, policy: BaseDecisionPolicy | None = None, writer: TrainPlatform | None = None):
        self.cfg = cfg
        self.train_cfg = cfg.get("train", {})
        self.seed = int(cfg.get("seed", self.train_cfg.get("seed", 0)))
        self.exp_name = cfg.get("name") or f"{self.algo_name}_lam{cfg.get('lam', 0.05):g}"
        out_root = Path(cfg.get("output_dir", "checkpoints"))
        self.save_dir = out_root / self.exp_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.policy = policy or build_policy(cfg.get("model", {}), seed=self.seed)
        self.writer = writer or build_platform(self.save_dir, cfg=cfg, name=self.exp_name)

        self.lr = float(self.train_cfg.get("lr", 1e-3 if self.policy.name == "linear_softmax" else 5e-5))
        self.min_lr = float(self.train_cfg.get("min_lr", self.lr * 0.1))
        self.lr_schedule = self.train_cfg.get("lr_schedule", "cosine")
        self.warmup_ratio = float(self.train_cfg.get("warmup_ratio", 0.05))
        self.max_grad_norm = float(self.train_cfg.get("max_grad_norm", 1.0))
        self.batch_size = int(self.train_cfg.get("batch_size", 16))
        self.epochs = int(self.train_cfg.get("epochs", 10))
        self.eval_every = int(self.train_cfg.get("eval_every", 1))
        self.save_every = int(self.train_cfg.get("save_every", 0))

        self.global_step = 0
        self.epoch_num = 0
        self.best_metric = -float("inf")
        self.best_ckpt_path: Path | None = None
        self.terminate_flag = False
        self.start_time = time.time()

    def _install_sigterm_handler(self):
        """Gracefully checkpoint if Slurm sends SIGTERM near wall-clock limit (same pattern as InterMimic)."""
        if threading.current_thread() is not threading.main_thread():
            return None
        prev = signal.getsignal(signal.SIGTERM)

        def _handler(sig, _frame):
            if sig == signal.SIGTERM and not self.terminate_flag:
                self.terminate_flag = True
                ckpt = self.save_checkpoint("sigterm_interrupt", {"interrupted_at_step": self.global_step})
                print(f"[SIGTERM] Saved interrupt checkpoint -> {ckpt}")

        signal.signal(signal.SIGTERM, _handler)
        return prev

    def _restore_sigterm_handler(self, prev) -> None:
        if prev is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev)

    def save_checkpoint(self, tag: str, metrics: dict[str, Any] | None = None) -> Path:
        ckpt_dir = self.save_dir / tag
        meta = {
            "algo": self.algo_name,
            "exp_name": self.exp_name,
            "epoch": self.epoch_num,
            "global_step": self.global_step,
            "lam": self.cfg.get("lam", 0.05),
            "mu": self.cfg.get("mu", DEFAULT_MU),
            "metrics": metrics or {},
        }
        self.policy.save(ckpt_dir, extra_meta=meta)
        return ckpt_dir

    def update_best(self, score: float, metrics: dict[str, Any]) -> bool:
        if score >= self.best_metric:
            self.best_metric = score
            self.best_ckpt_path = self.save_checkpoint("best", metrics)
            return True
        return False

    def finalize_training(self, summary: dict[str, Any], close_writer: bool = True) -> dict[str, Any]:
        last_path = self.save_checkpoint("last", summary)
        if self.best_ckpt_path is None:
            self.best_ckpt_path = self.save_checkpoint("best", summary)
        out = {
            "algo": self.algo_name,
            "exp_name": self.exp_name,
            "save_dir": str(self.save_dir),
            "best_checkpoint": str(self.best_ckpt_path),
            "last_checkpoint": str(last_path),
            "best_metric": round(float(self.best_metric), 6) if math.isfinite(self.best_metric) else None,
            "wandb_url": self.writer.run_url,
            "elapsed_sec": round(time.time() - self.start_time, 2),
            **summary,
        }
        self.writer.add_summary({"best_val_metric": out["best_metric"], "elapsed_sec": out["elapsed_sec"]})
        write_json(self.save_dir / "train_summary.json", out)
        if close_writer:
            self.writer.close()
        return out
