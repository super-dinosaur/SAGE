"""Experiment Runner (modeled after InterMimic's ``run.py`` / ``Runner``).

Dispatches single-stage training (``sft``, ``dpo``, ``tree_ppo``, ``online_ppo``),
multi-stage warm-started pipelines (e.g. ``sft -> dpo`` or ``sft -> tree_ppo -> online_ppo``),
and held-out ``CommPlayer`` evaluation from a single YAML/JSON configuration.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from ..utils import load_config
from .dpo_agent import DPOAgent
from .models import load_policy_from_checkpoint
from .player import CommPlayer
from .ppo_agent import PPOAgent
from .sft_agent import SFTAgent


def build_train_argparser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="SAGE policy training runner (SFT / DPO / IPO / Tree-PPO / Online-PPO)")
    p.add_argument("--config", required=True, help="Path to YAML/JSON training config")
    p.add_argument("--algo", choices=["sft", "dpo", "ipo", "tree_ppo", "online_ppo", "pipeline"], help="Override algorithm")
    p.add_argument("--run-dir", help="Override data.run_dir (e.g. runs/pilot_qwen3_v2)")
    p.add_argument("--split-dir", help="Override data.split_dir (e.g. runs/mock/splits)")
    p.add_argument("--init-from", help="Initialize policy from checkpoint directory (e.g. checkpoints/qwen_sft/best)")
    p.add_argument("--model", help="Override model.model_name_or_path (for HF policies)")
    p.add_argument("--lam", type=float, help="Override communication cost penalty λ")
    p.add_argument("--mu", type=float, help="Override step cost penalty μ")
    p.add_argument("--epochs", type=int, help="Override train.epochs")
    p.add_argument("--batch-size", type=int, help="Override train.batch_size")
    p.add_argument("--lr", type=float, help="Override train.lr")
    p.add_argument("--seed", type=int, help="Override random seed")
    p.add_argument("--output", help="Override output_dir (default: checkpoints)")
    p.add_argument("--name", help="Override experiment name")
    p.add_argument("--no-eval", action="store_true", help="Skip automatic CommPlayer evaluation after training")
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    return p


def apply_train_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.algo:
        cfg["algo"] = args.algo
    if args.run_dir:
        cfg.setdefault("data", {})["run_dir"] = args.run_dir
    if args.split_dir:
        cfg.setdefault("data", {})["split_dir"] = args.split_dir
    if args.init_from:
        cfg.setdefault("model", {})["init_from"] = args.init_from
    if args.model:
        cfg.setdefault("model", {})["model_name_or_path"] = args.model
    if args.lam is not None:
        cfg["lam"] = args.lam
    if args.mu is not None:
        cfg["mu"] = args.mu
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg.setdefault("train", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg.setdefault("train", {})["lr"] = args.lr
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.output:
        cfg["output_dir"] = args.output
    if args.name:
        cfg["name"] = args.name
    if args.no_eval:
        cfg["eval_after_train"] = False
    if args.wandb:
        backends = list(cfg.setdefault("logging", {}).get("backends", ["jsonl"]))
        if "wandb" not in backends:
            backends.append("wandb")
        cfg["logging"]["backends"] = backends
    return cfg


def build_eval_argparser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Evaluate a trained SAGE communication-decision checkpoint")
    p.add_argument("--config", required=True, help="Path to YAML/JSON config")
    p.add_argument("--checkpoint", required=True, help="Path to saved checkpoint dir (e.g. checkpoints/exp/best)")
    p.add_argument("--run-dir", help="Override data.run_dir")
    p.add_argument("--split-dir", help="Override data.split_dir")
    p.add_argument("--out", help="Output directory for eval_report.md and eval_summary.json")
    p.add_argument("--lam", type=float, help="Target λ for multi-step episode evaluation")
    p.add_argument("--mu", type=float, help="Target μ step cost")
    p.add_argument("--lams", type=float, nargs="*", help="λ values for counterfactual DataTree Pareto sweep")
    p.add_argument("--stochastic", action="store_true", help="Sample actions stochastically instead of greedy argmax")
    return p


class Runner:
    def __init__(self, cfg: dict):
        self.cfg = copy.deepcopy(cfg)

    @classmethod
    def from_file(cls, path: str | Path, **overrides) -> "Runner":
        cfg = load_config(path)
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
        return cls(cfg)

    def _run_single_stage(self, stage_cfg: dict) -> dict[str, Any]:
        algo = str(stage_cfg.get("algo", "dpo")).lower()
        do_eval = bool(stage_cfg.get("eval_after_train", True))
        if do_eval:
            stage_cfg["_defer_writer_close"] = True
        if algo == "sft":
            agent = SFTAgent(stage_cfg)
        elif algo in ("dpo", "ipo"):
            if algo == "ipo":
                stage_cfg.setdefault("dpo", {})["loss_type"] = "ipo"
            agent = DPOAgent(stage_cfg)
        elif algo in ("ppo", "tree_ppo", "offline_ppo"):
            if algo in ("tree_ppo", "offline_ppo"):
                stage_cfg.setdefault("ppo", {})["mode"] = "tree"
            agent = PPOAgent(stage_cfg)
        elif algo == "online_ppo":
            stage_cfg.setdefault("ppo", {})["mode"] = "online"
            agent = PPOAgent(stage_cfg)
        else:
            raise ValueError(f"unknown algo {algo!r}; choose from 'sft', 'dpo', 'ipo', 'tree_ppo', 'online_ppo', 'pipeline'")

        res = agent.train()
        if do_eval:
            writer = agent.writer
            # Free training model VRAM before loading best_ckpt for evaluation (critical on 10-16GB GPUs!)
            agent.policy = None  # type: ignore[assignment]
            del agent
            import gc
            gc.collect()
            try:
                import torch  # type: ignore
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

            try:
                best_ckpt = res["best_checkpoint"]
                eval_dir = Path(res["save_dir"]) / "eval"
                run_eps = bool(stage_cfg.get("eval_episodes", True))
                include_base = bool(stage_cfg.get("eval_include_baselines", True))
                player = CommPlayer(stage_cfg, checkpoint_path=best_ckpt)
                ev = player.run_full_evaluation(out_dir=eval_dir, include_baselines=include_base, run_episodes=run_eps)
                res["evaluation"] = ev
                # Stream test-set Pareto curve & episode metrics directly into W&B run!
                pareto = ev.get("tree_pareto", [])
                if pareto:
                    cols = ["lam", "mu", "trained_greedy", "trained_expected", "never_ask",
                            "always_B", "always_C", "oracle", "oracle_acc", "rate_NO_COMM", "rate_ASK_B", "rate_ASK_C"]
                    writer.add_table("eval/pareto_sweep", cols, [[r.get(c) for c in cols] for r in pareto])
                    target_lam = float(stage_cfg.get("lam", 0.05))
                    for r in pareto:
                        if abs(float(r["lam"]) - target_lam) < 1e-6:
                            writer.add_summary({
                                "test/greedy_value": r["trained_greedy"],
                                "test/expected_value": r["trained_expected"],
                                "test/never_ask": r["never_ask"],
                                "test/oracle": r["oracle"],
                                "test/oracle_acc": r["oracle_acc"],
                                "test/rate_NO_COMM": r["rate_NO_COMM"],
                                "test/rate_ASK_B": r["rate_ASK_B"],
                                "test/rate_ASK_C": r["rate_ASK_C"],
                            })
                ep_trained = ev.get("episodes", {}).get("trained")
                if ep_trained and ep_trained.get("n_episodes"):
                    writer.add_summary({
                        "test_episode/value": ep_trained["value"],
                        "test_episode/success": ep_trained["success"],
                        "test_episode/cost": ep_trained["cost"],
                        "test_episode/asks_per_episode": ep_trained["asks_per_episode"],
                    })
                    ep_cols = ["policy", "value", "success", "cost", "steps", "asks_per_episode", "asks_B", "asks_C"]
                    ep_rows = [[v.get(c) for c in ep_cols] for v in ev["episodes"].values() if v.get("n_episodes")]
                    writer.add_table("eval/episode_comparison", ep_cols, ep_rows)
                del player
                gc.collect()
                try:
                    import torch  # type: ignore
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
            finally:
                writer.close()
        return res

    def train(self) -> dict[str, Any]:
        algo = str(self.cfg.get("algo", "dpo")).lower()
        if algo != "pipeline":
            return self._run_single_stage(copy.deepcopy(self.cfg))

        # Multi-stage pipeline: e.g. stages: [{algo: sft, ...}, {algo: dpo, ...}]
        stages = self.cfg.get("stages", [])
        if not stages:
            raise ValueError("algo='pipeline' requires a non-empty 'stages' list in config")
        base_name = self.cfg.get("name", "sage_pipeline")
        prev_best: str | None = None
        stage_results = []
        for idx, st_override in enumerate(stages):
            merged = copy.deepcopy(self.cfg)
            merged.pop("stages", None)
            for k, v in st_override.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k].update(v)
                else:
                    merged[k] = v
            st_algo = merged["algo"]
            merged["name"] = st_override.get("name") or f"{base_name}_stage{idx + 1}_{st_algo}"
            if prev_best is not None:
                merged.setdefault("model", {})["init_from"] = prev_best
            merged["eval_after_train"] = bool(st_override.get("eval_after_train", idx == len(stages) - 1))
            res = self._run_single_stage(merged)
            prev_best = res["best_checkpoint"]
            stage_results.append(res)

        return {
            "algo": "pipeline",
            "name": base_name,
            "final_checkpoint": prev_best,
            "stages": stage_results,
        }

    def evaluate(self, checkpoint_path: str | Path, out_dir: str | Path | None = None,
                 lams: list[float] | None = None, deterministic: bool = True) -> dict[str, Any]:
        policy = load_policy_from_checkpoint(checkpoint_path)
        player = CommPlayer(self.cfg, policy=policy)
        target_out = out_dir or (Path(checkpoint_path).parent / "eval")
        return player.run_full_evaluation(out_dir=target_out, lams=lams, deterministic=deterministic)
