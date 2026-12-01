"""Supervised Fine-Tuning (SFT) warm-start trainer for SAGE interaction decisions."""
from __future__ import annotations

import numpy as np

from ..utils import DEFAULT_MU, read_jsonl
from .common_agent import CommonCommAgent, compute_scheduled_lr, evaluate_policy_on_tree
from .datasets import SFTDataset, resolve_data_paths


class SFTAgent(CommonCommAgent):
    algo_name = "sft"

    def __init__(self, cfg: dict, policy=None, writer=None):
        super().__init__(cfg, policy=policy, writer=writer)
        lam = float(cfg.get("lam", 0.05))
        mu = float(cfg.get("mu", DEFAULT_MU))
        data_cfg = cfg.get("data", {})
        paths = resolve_data_paths(data_cfg, fmt="sft", lam=lam, mu=mu)
        if not paths["train"] or not paths["train"].exists():
            raise FileNotFoundError(f"SFT train file not found; resolved paths={paths}")

        sft_cfg = cfg.get("sft", {})
        min_conf = sft_cfg.get("min_confidence", "all")
        use_weights = bool(sft_cfg.get("use_weights", True))

        self.train_ds = SFTDataset.from_jsonl(paths["train"], min_confidence=min_conf, use_weights=use_weights)
        self.val_ds = (
            SFTDataset.from_jsonl(paths["val"], min_confidence="all", use_weights=False)
            if paths["val"] and paths["val"].exists()
            else None
        )
        rl_paths = resolve_data_paths(data_cfg, fmt="rl", lam=lam, mu=mu)
        self.val_rl_rows = read_jsonl(rl_paths["val"]) if rl_paths["val"] and rl_paths["val"].exists() else []
        if not self.val_rl_rows and rl_paths["train"] and rl_paths["train"].exists():
            self.val_rl_rows = read_jsonl(rl_paths["train"])

    def evaluate_sft(self, ds: SFTDataset) -> dict[str, float]:
        if not len(ds):
            return {}
        prompts = [r["prompt"] for r in ds.rows]
        y = np.array([r["action_idx"] for r in ds.rows], dtype=np.int64)
        lps = self.policy.predict_log_probs(prompts)
        nll = -lps[np.arange(len(y)), y]
        preds = np.argmax(lps, axis=-1)
        return {
            "loss": round(float(np.mean(nll)), 5),
            "acc": round(float(np.mean(preds == y)), 4),
        }

    def train(self) -> dict:
        if len(self.train_ds) == 0:
            raise ValueError("SFTDataset has 0 training examples")
        prev_sig = self._install_sigterm_handler()
        steps_per_epoch = max(1, (len(self.train_ds) + self.batch_size - 1) // self.batch_size)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = int(round(total_steps * self.warmup_ratio))

        last_val: dict[str, float] = {}
        try:
            for epoch in range(1, self.epochs + 1):
                if self.terminate_flag:
                    break
                self.epoch_num = epoch
                ep_losses, ep_accs = [], []
                for batch in self.train_ds.iter_batches(self.batch_size, seed=self.seed + epoch, shuffle=True):
                    cur_lr = compute_scheduled_lr(
                        self.global_step, total_steps, self.lr, self.min_lr, warmup_steps, self.lr_schedule
                    )
                    m = self.policy.sft_step(batch, lr=cur_lr, max_grad_norm=self.max_grad_norm)
                    self.global_step += 1
                    ep_losses.append(m["loss"])
                    ep_accs.append(m["acc"])
                    self.writer.add_scalars({"lr": cur_lr, **m}, self.global_step, group_name="train_step")

                train_metrics = {
                    "epoch": epoch,
                    "loss": round(sum(ep_losses) / max(1, len(ep_losses)), 5),
                    "acc": round(sum(ep_accs) / max(1, len(ep_accs)), 4),
                }
                self.writer.add_scalars(train_metrics, epoch, group_name="train")

                if epoch % self.eval_every == 0 or epoch == self.epochs:
                    val_metrics: dict[str, float] = {}
                    if self.val_ds and len(self.val_ds) > 0:
                        val_metrics.update({f"sft_{k}": v for k, v in self.evaluate_sft(self.val_ds).items()})
                    if self.val_rl_rows:
                        val_metrics.update(evaluate_policy_on_tree(self.policy, self.val_rl_rows))
                    if not val_metrics:
                        val_metrics = {f"sft_{k}": v for k, v in train_metrics.items() if k != "epoch"}
                    self.writer.add_scalars(val_metrics, epoch, group_name="val")
                    score = val_metrics.get("expected_value", val_metrics.get("sft_acc", -train_metrics["loss"]))
                    self.update_best(float(score), {"train": train_metrics, "val": val_metrics})
                    last_val = val_metrics

                if self.save_every > 0 and epoch % self.save_every == 0:
                    self.save_checkpoint(f"epoch_{epoch:03d}", {"train": train_metrics, "val": last_val})
        finally:
            self._restore_sigterm_handler(prev_sig)

        return self.finalize_training(
            {"final_val": last_val, "n_train": len(self.train_ds)},
            close_writer=not bool(self.cfg.get("_defer_writer_close", False)),
        )
