"""Datasets and experience buffers for SFT, DPO, Offline Tree-PPO, and Online Rollout-PPO.

Handles scenario-stratified splits, automatic zero-call re-export when a new ``(lam, mu)`` is
requested against an existing ``tree.json``, contrastive batching, and GAE / GRPO advantage buffers.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from ..export import export
from ..rl import stratified_batches
from ..split import write_splits
from ..utils import ACTIONS, DEFAULT_MU, derive_seed, read_json, read_jsonl, write_jsonl

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}


def format_tag(lam: float, mu: float = DEFAULT_MU) -> str:
    return f"lam{lam:g}" + (f"_mu{mu:g}" if mu else "")


def _ensure_export_file(dir_path: Path, fmt: str, lam: float, mu: float, is_test: bool = False, **export_kw) -> Path:
    """Return path to ``<fmt>_<tag>.jsonl``, generating it from ``tree.json`` if needed (zero API calls)."""
    tag = format_tag(lam, mu)
    target = dir_path / f"{fmt}_{tag}.jsonl"
    if target.exists():
        return target
    tree_path = dir_path / "tree.json"
    if not tree_path.exists() and (dir_path.parent / "tree.json").exists():
        tree_path = dir_path.parent / "tree.json"
    if not tree_path.exists():
        raise FileNotFoundError(f"neither {target} nor {tree_path} exists")
    raw = read_json(tree_path)
    kw = {**export_kw, "balance": False, "low_conf": "mark"} if is_test else export_kw
    rows = export(raw, fmt, lam=lam, mu=mu, **kw)
    write_jsonl(target, rows)
    return target


def resolve_data_paths(data_cfg: dict, fmt: str, lam: float, mu: float = DEFAULT_MU, root: Path | None = None) -> dict[str, Path | None]:
    """Resolve train / val / test JSONL and scenario files from flexible ``data`` config."""
    base = root or Path(".")
    out: dict[str, Path | None] = {"train": None, "val": None, "test": None,
                                    "train_scenarios": None, "val_scenarios": None, "test_scenarios": None}

    if data_cfg.get("train_file"):
        out["train"] = base / data_cfg["train_file"]
    if data_cfg.get("val_file"):
        out["val"] = base / data_cfg["val_file"]
    if data_cfg.get("test_file"):
        out["test"] = base / data_cfg["test_file"]
    for k in ("train_scenarios", "val_scenarios", "test_scenarios"):
        if data_cfg.get(k):
            out[k] = base / data_cfg[k]

    split_dir = Path(base / data_cfg["split_dir"]) if data_cfg.get("split_dir") else None
    run_dir = Path(base / data_cfg["run_dir"]) if data_cfg.get("run_dir") else None

    if run_dir is not None and split_dir is None:
        cand_split = run_dir / "splits"
        if cand_split.exists():
            split_dir = cand_split
        elif data_cfg.get("auto_split", True) and (run_dir / "tree.json").exists() and (run_dir / "scenarios.jsonl").exists():
            ratios = tuple(data_cfg.get("split_ratios", [0.8, 0.1, 0.1]))
            seed = int(data_cfg.get("split_seed", 0))
            write_splits(str(run_dir), str(cand_split), ratios=ratios, seed=seed, lams=(lam,), mu=mu)
            split_dir = cand_split
        elif (run_dir / "exports").exists():
            exp_dir = run_dir / "exports"
            if out["train"] is None and fmt in ("sft", "dpo", "rl"):
                out["train"] = _ensure_export_file(exp_dir, fmt, lam, mu)
            if out["train_scenarios"] is None and (run_dir / "scenarios.jsonl").exists():
                out["train_scenarios"] = run_dir / "scenarios.jsonl"
            if out["test_scenarios"] is None and (run_dir / "scenarios.jsonl").exists():
                out["test_scenarios"] = run_dir / "scenarios.jsonl"

    if split_dir is not None:
        for sp in ("train", "val", "test"):
            sp_dir = split_dir / sp
            if not sp_dir.exists():
                continue
            if out[sp] is None and fmt in ("sft", "dpo", "rl"):
                out[sp] = _ensure_export_file(sp_dir, fmt, lam, mu, is_test=(sp == "test"))
            sc_file = sp_dir / "scenarios.jsonl"
            if out[f"{sp}_scenarios"] is None and sc_file.exists():
                out[f"{sp}_scenarios"] = sc_file

    return out


# ============================================================================== SFT Dataset
class SFTDataset:
    def __init__(self, rows: list[dict], min_confidence: str = "all", use_weights: bool = True):
        if min_confidence == "high":
            rows = [r for r in rows if r.get("confidence") == "high"]
        self.rows = []
        for r in rows:
            msgs = r["messages"]
            prompt = msgs[:-1] if msgs and msgs[-1].get("role") == "assistant" else msgs
            label = r["label"]
            if label not in ACTION_TO_IDX:
                continue
            w = float(r.get("weight", 1.0)) if use_weights else 1.0
            self.rows.append({
                "state_id": r.get("state_id", ""),
                "scenario_type": r.get("scenario_type", ""),
                "prompt": prompt,
                "label": label,
                "action_idx": ACTION_TO_IDX[label],
                "weight": w,
                "confidence": r.get("confidence", "high"),
                "sample_prob": float(r.get("sample_prob", 1.0)),
                "q": r.get("q", {}),
            })

    @classmethod
    def from_jsonl(cls, path: str | Path, **kw) -> "SFTDataset":
        return cls(read_jsonl(path), **kw)

    def __len__(self) -> int:
        return len(self.rows)

    def iter_batches(self, batch_size: int = 16, seed: int = 0, shuffle: bool = True) -> Iterator[list[dict]]:
        idxs = list(range(len(self.rows)))
        if shuffle:
            random.Random(seed).shuffle(idxs)
        for start in range(0, len(idxs), batch_size):
            yield [self.rows[i] for i in idxs[start: start + batch_size]]


# ============================================================================== DPO Dataset
class DPODataset:
    def __init__(self, rows: list[dict], min_margin: float = 0.0, margin_weighting: str = "none",
                 use_weights: bool = True):
        self.rows = []
        raw_weights = []
        kept = []
        for r in rows:
            margin = float(r.get("margin", 0.0))
            if margin < min_margin:
                continue
            chosen, rejected = r["chosen"], r["rejected"]
            if chosen not in ACTION_TO_IDX or rejected not in ACTION_TO_IDX or chosen == rejected:
                continue
            base_w = float(r.get("weight", 1.0)) if use_weights else 1.0
            if margin_weighting == "linear":
                mw = max(margin, 1e-4)
            elif margin_weighting == "sqrt":
                mw = math.sqrt(max(margin, 1e-4))
            elif margin_weighting == "none":
                mw = 1.0
            else:
                raise ValueError(f"unknown margin_weighting {margin_weighting!r}")
            raw_weights.append(base_w * mw)
            kept.append((r, margin))

        mean_w = (sum(raw_weights) / len(raw_weights)) if raw_weights else 1.0
        mean_w = mean_w if mean_w > 0 else 1.0
        for idx, ((r, margin), w) in enumerate(zip(kept, raw_weights)):
            self.rows.append({
                "pair_idx": idx,
                "state_id": r.get("state_id", f"pair_{idx}"),
                "scenario_type": r.get("scenario_type", ""),
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "chosen_idx": ACTION_TO_IDX[r["chosen"]],
                "rejected_idx": ACTION_TO_IDX[r["rejected"]],
                "margin": margin,
                "weight": w / mean_w,
            })

    @classmethod
    def from_jsonl(cls, path: str | Path, **kw) -> "DPODataset":
        return cls(read_jsonl(path), **kw)

    def __len__(self) -> int:
        return len(self.rows)

    def iter_batches(self, batch_size: int = 16, seed: int = 0, shuffle: bool = True) -> Iterator[list[dict]]:
        idxs = list(range(len(self.rows)))
        if shuffle:
            random.Random(seed).shuffle(idxs)
        for start in range(0, len(idxs), batch_size):
            yield [self.rows[i] for i in idxs[start: start + batch_size]]


# ============================================================================== Offline Tree-RL Dataset
class TreeRLDataset:
    """Dataset wrapper over ``rl_lam*.jsonl`` with contrastive batching and old/ref logprob caches."""

    def __init__(self, rows: list[dict], drop_incomplete: bool = False, use_ipw: bool = True,
                 normalize_advantages: bool = False):
        self.raw_rows = [r for r in rows if r.get("siblings_complete", False) or not drop_incomplete]
        self.use_ipw = use_ipw
        self.normalize_advantages = normalize_advantages
        self.rows: list[dict] = []
        all_advs = []
        for r in self.raw_rows:
            acts = r.get("actions", {})
            if not acts:
                continue
            adv_vec = [0.0, 0.0, 0.0]
            q_vec = [0.0, 0.0, 0.0]
            mask_vec = [0.0, 0.0, 0.0]
            beh_lp = [None, None, None]
            for a, idx in ACTION_TO_IDX.items():
                if a in acts:
                    adv_vec[idx] = float(acts[a]["advantage"])
                    q_vec[idx] = float(acts[a]["Q"])
                    mask_vec[idx] = 1.0
                    beh_lp[idx] = acts[a].get("action_logprob")
                    all_advs.append(adv_vec[idx])
            has_beh = all(x is not None for x in beh_lp) and all(m > 0 for m in mask_vec)
            self.rows.append({
                "state_id": r["state_id"],
                "scenario_id": r.get("scenario_id", ""),
                "scenario_type": r.get("scenario_type", ""),
                "prompt": r["policy_messages"],
                "policy_input": r.get("policy_input", ""),
                "advantages": adv_vec,
                "q_values": q_vec,
                "action_mask": mask_vec,
                "behavior_logprobs": [float(x) for x in beh_lp] if has_beh else None,
                "importance_weight": float(r.get("importance_weight", 1.0)) if use_ipw else 1.0,
                "sample_prob": float(r.get("sample_prob", 1.0)),
                "siblings_complete": bool(r.get("siblings_complete", False)),
                "is_contrastive": bool(r.get("is_contrastive", False)),
                "q_spread": float(r.get("q_spread", 0.0)),
            })

        if normalize_advantages and len(all_advs) > 1:
            mu_a = sum(all_advs) / len(all_advs)
            sd_a = math.sqrt(sum((x - mu_a) ** 2 for x in all_advs) / len(all_advs)) + 1e-6
            for r in self.rows:
                r["advantages"] = [(a - mu_a) / sd_a if m > 0 else 0.0 for a, m in zip(r["advantages"], r["action_mask"])]

        # Normalise state importance weights to mean 1 so learning rates stay invariant to IPW scale
        if self.rows:
            mw = sum(r["importance_weight"] for r in self.rows) / len(self.rows)
            mw = mw if mw > 0 else 1.0
            for r in self.rows:
                r["weight"] = r["importance_weight"] / mw

    @classmethod
    def from_jsonl(cls, path: str | Path, **kw) -> "TreeRLDataset":
        return cls(read_jsonl(path), **kw)

    def __len__(self) -> int:
        return len(self.rows)

    def iter_batches(self, batch_size: int = 32, contrast_frac: tuple[float, float] = (0.3, 0.5),
                     seed: int = 0) -> Iterator[list[dict]]:
        return stratified_batches(self.rows, batch_size=batch_size, contrast_frac=contrast_frac,
                                  seed=seed, drop_incomplete=False)


# ============================================================================== Online Rollout Buffer
@dataclass
class StepTransition:
    prompt: list[dict]
    action_idx: int
    old_logprob: float
    old_all_logprobs: list[float]
    ref_all_logprobs: list[float] | None
    value: float
    reward: float
    done: bool
    episode_id: int
    group_id: str
    weight: float = 1.0
    advantage: float = 0.0
    ret: float = 0.0


@dataclass
class RolloutBuffer:
    """Stores on-policy trajectories collected from ``VecCommEnv`` and computes GAE or GRPO advantages."""

    transitions: list[StepTransition] = field(default_factory=list)
    episode_metrics: list[dict] = field(default_factory=list)

    def add_episode(self, steps: list[StepTransition], ep_info: dict) -> None:
        self.transitions.extend(steps)
        self.episode_metrics.append(ep_info)

    def finalize(self, adv_mode: str = "gae", gamma: float = 1.0, gae_lambda: float = 0.95,
                 normalize_advantages: bool = True) -> None:
        by_ep: dict[int, list[StepTransition]] = {}
        for tr in self.transitions:
            by_ep.setdefault(tr.episode_id, []).append(tr)

        if adv_mode == "gae":
            for ep_steps in by_ep.values():
                gae = 0.0
                next_val = 0.0
                for tr in reversed(ep_steps):
                    non_term = 0.0 if tr.done else 1.0
                    delta = tr.reward + gamma * next_val * non_term - tr.value
                    gae = delta + gamma * gae_lambda * non_term * gae
                    tr.advantage = gae
                    tr.ret = tr.advantage + tr.value
                    next_val = tr.value
        elif adv_mode == "grpo":
            # Compute discounted Monte-Carlo return per episode, then normalize within each scenario group_id
            ep_returns: dict[int, float] = {}
            by_group: dict[str, list[int]] = {}
            for eid, ep_steps in by_ep.items():
                g_ret = 0.0
                for tr in reversed(ep_steps):
                    g_ret = tr.reward + gamma * g_ret
                    tr.ret = g_ret
                ep_returns[eid] = ep_steps[0].ret
                by_group.setdefault(ep_steps[0].group_id, []).append(eid)
            for gid, eids in by_group.items():
                vals = [ep_returns[e] for e in eids]
                mu = sum(vals) / len(vals)
                if len(vals) > 1:
                    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
                    adv_map = {e: (ep_returns[e] - mu) / (sd + 1e-6) if sd > 1e-8 else 0.0 for e in eids}
                else:
                    adv_map = {eids[0]: ep_returns[eids[0]] - mu}
                for e in eids:
                    for tr in by_ep[e]:
                        tr.advantage = adv_map[e]
        else:
            raise ValueError(f"unknown adv_mode {adv_mode!r}; choose 'gae' or 'grpo'")

        if normalize_advantages and len(self.transitions) > 1 and adv_mode == "gae":
            advs = [t.advantage for t in self.transitions]
            mu = sum(advs) / len(advs)
            sd = math.sqrt(sum((a - mu) ** 2 for a in advs) / len(advs))
            if sd > 1e-8:
                for t in self.transitions:
                    t.advantage = (t.advantage - mu) / (sd + 1e-6)

    def iter_batches(self, batch_size: int = 32, seed: int = 0, shuffle: bool = True) -> Iterator[list[StepTransition]]:
        idxs = list(range(len(self.transitions)))
        if shuffle:
            random.Random(seed).shuffle(idxs)
        for start in range(0, len(idxs), batch_size):
            yield [self.transitions[i] for i in idxs[start: start + batch_size]]

    def summary(self) -> dict[str, float]:
        if not self.episode_metrics:
            return {"n_episodes": 0, "n_transitions": len(self.transitions)}
        n = len(self.episode_metrics)
        mean_fn = lambda k: sum(float(m.get(k, 0.0)) for m in self.episode_metrics) / n  # noqa: E731
        return {
            "n_episodes": n,
            "n_transitions": len(self.transitions),
            "return_mean": round(mean_fn("episode_return"), 4),
            "success_mean": round(mean_fn("R_task"), 4),
            "cost_mean": round(mean_fn("C_comm"), 4),
            "steps_mean": round(mean_fn("n_steps"), 4),
            "asks_mean": round(mean_fn("total_asks"), 4),
        }
