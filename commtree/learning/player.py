"""Policy evaluation and Pareto-frontier reporting (modeled after InterMimic's ``common_player.py``).

Supports two complementary evaluation modes on held-out ``test`` splits:
  1. **Episode Rollout Evaluation**: Runs multi-step episodes in lock-step via ``VecCommEnv``
     against ``never_ask``, ``first_ask_B``, ``first_ask_C``, and ``behavior`` baselines.
  2. **Counterfactual Tree Evaluation**: Evaluates exact IPW-weighted policy value across any
     ``λ`` sweep on held-out ``tree.json`` / ``rl_lam*.jsonl`` with zero model calls.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import build_router, build_task
from ..export import export
from ..report import DEFAULT_LAMS, policy_values
from ..rl import VecCommEnv
from ..utils import ACTIONS, DEFAULT_MU, derive_seed, mean, read_json, read_jsonl, write_json
from .common_agent import evaluate_policy_on_tree
from .datasets import resolve_data_paths
from .models import BaseDecisionPolicy, IDX_TO_ACTION, load_policy_from_checkpoint


class CommPlayer:
    """Evaluates a trained ``BaseDecisionPolicy`` (or checkpoint) and generates reports."""

    def __init__(self, cfg: dict, policy: BaseDecisionPolicy | None = None,
                 checkpoint_path: str | Path | None = None, task=None, router=None):
        self.cfg = cfg
        self.seed = int(cfg.get("seed", 0))
        self.lam = float(cfg.get("lam", 0.05))
        self.mu = float(cfg.get("mu", DEFAULT_MU))
        if policy is not None:
            self.policy = policy
        elif checkpoint_path is not None:
            self.policy = load_policy_from_checkpoint(checkpoint_path)
        else:
            raise ValueError("either policy or checkpoint_path must be provided to CommPlayer")

        self.task = task or build_task(cfg)
        self.router = router or build_router(cfg)
        self.base_role_a = self.router.roles["A"]

    def evaluate_episodes(self, scenarios: list[dict], lam: float | None = None, mu: float | None = None,
                          deterministic: bool = True, policy_mode: str = "trained") -> dict[str, Any]:
        """Run full multi-step episodes on ``scenarios`` via ``VecCommEnv``."""
        lam = self.lam if lam is None else float(lam)
        mu = self.mu if mu is None else float(mu)
        if not scenarios:
            return {"n_episodes": 0}

        if policy_mode == "trained":
            self.router.roles["A"] = self.policy.as_backend(
                deterministic=deterministic, fallback_act_backend=self.base_role_a
            )
        else:
            self.router.roles["A"] = self.base_role_a

        venv = VecCommEnv(self.task, self.router, lam=lam, mu=mu, step_cost_shaping=False)
        seeds = [derive_seed(self.seed, "eval", i, sc["scenario_id"]) for i, sc in enumerate(scenarios)]
        obses = venv.reset(scenarios, seeds=seeds)
        n_envs = venv.num_envs
        final_infos: list[dict] = [{} for _ in range(n_envs)]
        step_idx = 0

        while not all(venv.dones):
            active = [i for i, d in enumerate(venv.dones) if not d]
            decisions: list[str | None] = [None] * n_envs
            if policy_mode == "trained":
                prompts = [obses[i]["policy_messages"] for i in active]
                lps = self.policy.predict_log_probs(prompts)
                for j, env_i in enumerate(active):
                    if deterministic:
                        a_idx = int(np.argmax(lps[j]))
                    else:
                        probs = np.exp(lps[j] - np.max(lps[j]))
                        probs = probs / probs.sum()
                        import random

                        rng = random.Random(derive_seed(seeds[env_i], step_idx, "eval_sample"))
                        a_idx = rng.choices([0, 1, 2], weights=[float(p) for p in probs])[0]
                    decisions[env_i] = IDX_TO_ACTION[a_idx]
            elif policy_mode == "never_ask":
                for env_i in active:
                    decisions[env_i] = "NO_COMM"
            elif policy_mode == "first_ask_B":
                for env_i in active:
                    decisions[env_i] = "ASK_B" if step_idx == 0 else "NO_COMM"
            elif policy_mode == "first_ask_C":
                for env_i in active:
                    decisions[env_i] = "ASK_C" if step_idx == 0 else "NO_COMM"
            elif policy_mode == "behavior":
                from ..backends import Request, parse_label

                reqs = [
                    Request("A", "decide", obses[i]["policy_messages"], derive_seed(seeds[i], step_idx, "beh_dec"),
                            meta={"obs": obses[i]["obs"]}, max_tokens=8)
                    for i in active
                ]
                resps = self.base_role_a.batch(reqs)
                for env_i, r in zip(active, resps):
                    decisions[env_i] = parse_label(r.text) or "NO_COMM"
            else:
                raise ValueError(f"unknown policy_mode {policy_mode!r}")

            obses, _, dones, infos = venv.step(decisions)
            for env_i in active:
                if dones[env_i]:
                    final_infos[env_i] = infos[env_i]
            step_idx += 1

        self.router.roles["A"] = self.base_role_a
        succs = [float(inf["R_task"]) for inf in final_infos]
        costs = [float(inf["C_comm"]) for inf in final_infos]
        steps = [float(inf["n_steps"]) for inf in final_infos]
        asks_b = [float(inf.get("n_asks", {}).get("B", 0)) for inf in final_infos]
        asks_c = [float(inf.get("n_asks", {}).get("C", 0)) for inf in final_infos]
        vals = [r - lam * c - mu * s for r, c, s in zip(succs, costs, steps)]

        # Per scenario_type breakdown
        by_type: dict[str, list[float]] = {}
        for sc, v in zip(scenarios, vals):
            by_type.setdefault(sc.get("scenario_type", "unknown"), []).append(v)

        return {
            "policy": policy_mode,
            "n_episodes": n_envs,
            "lam": lam,
            "mu": mu,
            "value": round(mean(vals), 4),
            "success": round(mean(succs), 4),
            "cost": round(mean(costs), 4),
            "steps": round(mean(steps), 4),
            "asks_B": round(mean(asks_b), 4),
            "asks_C": round(mean(asks_c), 4),
            "asks_per_episode": round(mean([b + c for b, c in zip(asks_b, asks_c)]), 4),
            "value_by_scenario_type": {k: round(mean(vs), 4) for k, vs in sorted(by_type.items())},
        }

    def evaluate_tree_pareto(self, tree_raw: dict, lams: list[float] | None = None, mu: float | None = None) -> list[dict]:
        """Zero-call counterfactual evaluation of ``self.policy`` vs baselines across ``lams``."""
        lams = lams if lams is not None else list(DEFAULT_LAMS)
        mu = self.mu if mu is None else float(mu)
        rows_out = []
        for lam in lams:
            rl_rows = export(tree_raw, "rl", lam=lam, mu=mu)
            pol_m = evaluate_policy_on_tree(self.policy, rl_rows)
            base_m = policy_values(tree_raw, lam=lam, mu=mu, ipw=True)
            if not pol_m:
                continue
            rows_out.append({
                "lam": lam,
                "mu": mu,
                "trained_expected": pol_m["expected_value"],
                "trained_greedy": pol_m["greedy_value"],
                "oracle": base_m["oracle"]["value"],
                "never_ask": base_m["never_ask"]["value"],
                "always_B": base_m["always_B"]["value"],
                "always_C": base_m["always_C"]["value"],
                "oracle_acc": pol_m["oracle_acc"],
                "rate_NO_COMM": pol_m["rate_NO_COMM"],
                "rate_ASK_B": pol_m["rate_ASK_B"],
                "rate_ASK_C": pol_m["rate_ASK_C"],
                "n_states": pol_m["n_states"],
            })
        return rows_out

    def run_full_evaluation(self, out_dir: str | Path | None = None, include_baselines: bool = True,
                            lams: list[float] | None = None, deterministic: bool = True,
                            run_episodes: bool = True) -> dict[str, Any]:
        """Run both online episode rollouts and counterfactual tree Pareto sweep, writing Markdown + JSON."""
        data_cfg = self.cfg.get("data", {})
        paths = resolve_data_paths(data_cfg, fmt="rl", lam=self.lam, mu=self.mu)

        sc_path = paths["test_scenarios"] or paths["val_scenarios"] or paths["train_scenarios"]
        scenarios = read_jsonl(sc_path) if (run_episodes and sc_path and Path(sc_path).exists()) else []

        episode_results: dict[str, Any] = {}
        if scenarios:
            modes = ["trained"] + (["behavior", "never_ask", "first_ask_B", "first_ask_C"] if include_baselines else [])
            for m in modes:
                episode_results[m] = self.evaluate_episodes(
                    scenarios, lam=self.lam, mu=self.mu, deterministic=deterministic, policy_mode=m
                )

        # Locate test tree.json if available for counterfactual Pareto sweep
        tree_pareto: list[dict] = []
        tree_candidates = []
        if paths["test"] and Path(paths["test"]).parent.joinpath("tree.json").exists():
            tree_candidates.append(Path(paths["test"]).parent / "tree.json")
        if data_cfg.get("split_dir"):
            tree_candidates.append(Path(data_cfg["split_dir"]) / "test" / "tree.json")
        if data_cfg.get("run_dir"):
            tree_candidates.append(Path(data_cfg["run_dir"]) / "splits" / "test" / "tree.json")
            tree_candidates.append(Path(data_cfg["run_dir"]) / "tree.json")
        for tc in tree_candidates:
            if tc.exists():
                tree_pareto = self.evaluate_tree_pareto(read_json(tc), lams=lams, mu=self.mu)
                break

        report = {
            "policy": self.policy.name,
            "lam": self.lam,
            "mu": self.mu,
            "episodes": episode_results,
            "tree_pareto": tree_pareto,
        }

        if out_dir is not None:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            write_json(out_p / "eval_summary.json", report)
            (out_p / "eval_report.md").write_text(self._render_markdown(report), encoding="utf-8")
        return report

    @staticmethod
    def _render_markdown(report: dict[str, Any]) -> str:
        lines = [
            "# SAGE Policy Evaluation Report",
            "",
            f"- **Policy**: `{report['policy']}`",
            f"- **Target `λ`**: `{report['lam']}`  |  **Step Cost `μ`**: `{report['mu']}`",
            "",
        ]
        eps = report.get("episodes", {})
        if eps:
            lines += [
                "## 1. Multi-Step Episode Evaluation (`VecCommEnv`)",
                "",
                "| Policy | Net Value | Task Success | Comm Cost | Steps | Asks/Ep (B / C) | N |",
                "|---|---|---|---|---|---|---|",
            ]
            for k, v in eps.items():
                if not v.get("n_episodes"):
                    continue
                lines.append(
                    f"| `{k}` | **{v['value']}** | {v['success']} | {v['cost']} | {v['steps']} | "
                    f"{v['asks_per_episode']} ({v['asks_B']} / {v['asks_C']}) | {v['n_episodes']} |"
                )
            lines.append("")

        pareto = report.get("tree_pareto", [])
        if pareto:
            lines += [
                "## 2. Counterfactual DataTree `λ`-Sweep (IPW-Weighted)",
                "",
                "| `λ` | Trained (Greedy) | Trained (Expected) | Never Ask | Always B | Always C | Oracle | Oracle Acc | Action Mix (NO / B / C) |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for r in pareto:
                mix = f"{r['rate_NO_COMM']:.2f} / {r['rate_ASK_B']:.2f} / {r['rate_ASK_C']:.2f}"
                lines.append(
                    f"| {r['lam']} | **{r['trained_greedy']}** | {r['trained_expected']} | "
                    f"{r['never_ask']} | {r['always_B']} | {r['always_C']} | {r['oracle']} | "
                    f"{r['oracle_acc']} | {mix} |"
                )
            lines.append("")
        return "\n".join(lines) + "\n"
