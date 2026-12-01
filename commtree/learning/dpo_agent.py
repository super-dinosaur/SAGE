"""Direct Preference Optimization (DPO / IPO) trainer for SAGE selective interaction."""
from __future__ import annotations

import numpy as np

from ..utils import DEFAULT_MU, read_jsonl
from .common_agent import CommonCommAgent, compute_scheduled_lr, evaluate_policy_on_tree
from .datasets import DPODataset, resolve_data_paths


class DPOAgent(CommonCommAgent):
    algo_name = "dpo"

    def __init__(self, cfg: dict, policy=None, writer=None):
        super().__init__(cfg, policy=policy, writer=writer)
        lam = float(cfg.get("lam", 0.05))
        mu = float(cfg.get("mu", DEFAULT_MU))
        data_cfg = cfg.get("data", {})
        paths = resolve_data_paths(data_cfg, fmt="dpo", lam=lam, mu=mu)
        if not paths["train"] or not paths["train"].exists():
            raise FileNotFoundError(f"DPO train file not found; resolved paths={paths}")

        dpo_cfg = cfg.get("dpo", {})
        self.beta = float(dpo_cfg.get("beta", 0.2))
        self.loss_type = str(dpo_cfg.get("loss_type", "dpo"))
        self.label_smoothing = float(dpo_cfg.get("label_smoothing", 0.0))
        self.nll_coef = float(dpo_cfg.get("nll_coef", 0.05))
        min_margin = float(dpo_cfg.get("min_margin", 0.0))
        margin_weighting = str(dpo_cfg.get("margin_weighting", "sqrt"))
        use_weights = bool(dpo_cfg.get("use_weights", True))

        self.train_ds = DPODataset.from_jsonl(
            paths["train"], min_margin=min_margin, margin_weighting=margin_weighting, use_weights=use_weights
        )
        # Fallback if strict min_margin filtered out a tiny pilot split
        if len(self.train_ds) == 0 and min_margin > 0.0:
            self.train_ds = DPODataset.from_jsonl(
                paths["train"], min_margin=0.0, margin_weighting=margin_weighting, use_weights=use_weights
            )

        self.val_ds = (
            DPODataset.from_jsonl(paths["val"], min_margin=0.0, margin_weighting="none", use_weights=False)
            if paths["val"] and paths["val"].exists()
            else None
        )
        rl_paths = resolve_data_paths(data_cfg, fmt="rl", lam=lam, mu=mu)
        self.val_rl_rows = read_jsonl(rl_paths["val"]) if rl_paths["val"] and rl_paths["val"].exists() else []
        if not self.val_rl_rows and rl_paths["train"] and rl_paths["train"].exists():
            self.val_rl_rows = read_jsonl(rl_paths["train"])

    def _precompute_ref_cache(self, ds: DPODataset) -> np.ndarray:
        """Cache reference 3-way log-probs once before training (saves 50% forward compute & extra VRAM)."""
        if len(ds) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        unique_prompts: dict[str, list[dict]] = {}
        keys = []
        for r in ds.rows:
            k = r["state_id"]
            keys.append(k)
            if k not in unique_prompts:
                unique_prompts[k] = r["prompt"]
        ukeys = list(unique_prompts.keys())
        ulps = self.policy.compute_ref_log_probs([unique_prompts[k] for k in ukeys])
        by_key = {k: ulps[i] for i, k in enumerate(ukeys)}
        return np.stack([by_key[k] for k in keys], axis=0)

    def evaluate_dpo(self, ds: DPODataset, ref_cache: np.ndarray) -> dict[str, float]:
        if not len(ds):
            return {}
        lps = self.policy.predict_log_probs([r["prompt"] for r in ds.rows])
        cw = np.array([r["chosen_idx"] for r in ds.rows], dtype=np.int64)
        rj = np.array([r["rejected_idx"] for r in ds.rows], dtype=np.int64)
        idx = np.arange(len(ds))
        logratios = (lps[idx, cw] - ref_cache[idx, cw]) - (lps[idx, rj] - ref_cache[idx, rj])
        probs = np.exp(lps)
        kl = np.sum(probs * (lps - ref_cache), axis=-1)
        return {
            "pref_acc": round(float(np.mean(logratios > 0)), 4),
            "reward_margin": round(float(np.mean(self.beta * logratios)), 5),
            "kl_ref": round(float(np.mean(kl)), 5),
        }

    def train(self) -> dict:
        if len(self.train_ds) == 0:
            raise ValueError("DPODataset has 0 preference pairs")
        prev_sig = self._install_sigterm_handler()

        train_ref = self._precompute_ref_cache(self.train_ds)
        val_ref = self._precompute_ref_cache(self.val_ds) if self.val_ds and len(self.val_ds) > 0 else np.zeros((0, 3), dtype=np.float32)

        steps_per_epoch = max(1, (len(self.train_ds) + self.batch_size - 1) // self.batch_size)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = int(round(total_steps * self.warmup_ratio))

        last_val: dict[str, float] = {}
        try:
            for epoch in range(1, self.epochs + 1):
                if self.terminate_flag:
                    break
                self.epoch_num = epoch
                ep_losses, ep_accs, ep_margins = [], [], []
                for batch in self.train_ds.iter_batches(self.batch_size, seed=self.seed + epoch, shuffle=True):
                    cur_lr = compute_scheduled_lr(
                        self.global_step, total_steps, self.lr, self.min_lr, warmup_steps, self.lr_schedule
                    )
                    ref_sub = train_ref[[r["pair_idx"] for r in batch]]
                    m = self.policy.dpo_step(
                        batch, ref_sub, lr=cur_lr, beta=self.beta, loss_type=self.loss_type,
                        label_smoothing=self.label_smoothing, nll_coef=self.nll_coef,
                        max_grad_norm=self.max_grad_norm,
                    )
                    self.global_step += 1
                    ep_losses.append(m["loss"])
                    ep_accs.append(m["pref_acc"])
                    ep_margins.append(m["reward_margin"])
                    self.writer.add_scalars({"lr": cur_lr, **m}, self.global_step, group_name="train_step")

                train_metrics = {
                    "epoch": epoch,
                    "loss": round(sum(ep_losses) / max(1, len(ep_losses)), 5),
                    "pref_acc": round(sum(ep_accs) / max(1, len(ep_accs)), 4),
                    "reward_margin": round(sum(ep_margins) / max(1, len(ep_margins)), 5),
                }
                self.writer.add_scalars(train_metrics, epoch, group_name="train")

                if epoch % self.eval_every == 0 or epoch == self.epochs:
                    val_metrics: dict[str, float] = {}
                    if self.val_ds and len(self.val_ds) > 0:
                        val_metrics.update(self.evaluate_dpo(self.val_ds, val_ref))
                    if self.val_rl_rows:
                        val_metrics.update(evaluate_policy_on_tree(self.policy, self.val_rl_rows))
                    if not val_metrics:
                        val_metrics = {k: v for k, v in train_metrics.items() if k != "epoch"}
                    self.writer.add_scalars(val_metrics, epoch, group_name="val")
                    score = val_metrics.get("expected_value", val_metrics.get("pref_acc", -train_metrics["loss"]))
                    self.update_best(float(score), {"train": train_metrics, "val": val_metrics})
                    last_val = val_metrics

                if self.save_every > 0 and epoch % self.save_every == 0:
                    self.save_checkpoint(f"epoch_{epoch:03d}", {"train": train_metrics, "val": last_val})
        finally:
            self._restore_sigterm_handler(prev_sig)

        return self.finalize_training(
            {"final_val": last_val, "n_pairs": len(self.train_ds)},
            close_writer=not bool(self.cfg.get("_defer_writer_close", False)),
        )
