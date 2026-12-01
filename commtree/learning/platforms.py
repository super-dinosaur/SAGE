"""Experiment logging platforms (modeled after InterMimic's ``utils/train_platforms.py``).

Always records structured JSONL metrics locally (``metrics.jsonl``) and streams rich scalars,
action distributions, and Pareto evaluation tables to Weights & Biases (project ``SAGE``).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from ..backends import _resolve_api_key


class TrainPlatform:
    def __init__(self, save_dir: str | Path, name: str | None = None, config: dict | None = None):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.name = name or self.save_dir.name
        self.config = config or {}
        self.run_url: str | None = None

    def add_scalar(self, name: str, value: float, iteration: int, group_name: str | None = None) -> None:
        pass

    def add_scalars(self, scalars: dict[str, float], iteration: int, group_name: str | None = None) -> None:
        for k, v in scalars.items():
            if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                self.add_scalar(k, float(v), iteration, group_name=group_name)

    def add_table(self, name: str, columns: list[str], rows: list[list[Any]]) -> None:
        pass

    def add_summary(self, summary: dict[str, Any]) -> None:
        pass

    def report_args(self, args: dict[str, Any], name: str = "config") -> None:
        pass

    def close(self) -> None:
        pass


class NoPlatform(TrainPlatform):
    pass


class JsonlPlatform(TrainPlatform):
    """Lightweight local logger writing every scalar/step dictionary to ``metrics.jsonl``."""

    def __init__(self, save_dir: str | Path, name: str | None = None, config: dict | None = None):
        super().__init__(save_dir, name=name, config=config)
        self.metrics_path = self.save_dir / "metrics.jsonl"
        if config:
            self.report_args(config, name="config")

    def add_scalar(self, name: str, value: float, iteration: int, group_name: str | None = None) -> None:
        if not math.isfinite(float(value)):
            return
        key = f"{group_name}/{name}" if group_name else name
        rec = {"step": iteration, "time": round(time.time(), 3), key: float(value)}
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def add_scalars(self, scalars: dict[str, float], iteration: int, group_name: str | None = None) -> None:
        clean = {}
        for k, v in scalars.items():
            if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                key = f"{group_name}/{k}" if group_name else k
                clean[key] = float(v)
        if not clean:
            return
        rec = {"step": iteration, "time": round(time.time(), 3), **clean}
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def report_args(self, args: dict[str, Any], name: str = "config") -> None:
        with open(self.save_dir / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(args, f, indent=2, ensure_ascii=False)


class TensorboardPlatform(TrainPlatform):
    def __init__(self, save_dir: str | Path, name: str | None = None, config: dict | None = None):
        super().__init__(save_dir, name=name, config=config)
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore
        except ImportError:
            from tensorboardX import SummaryWriter  # type: ignore
        self.writer = SummaryWriter(log_dir=str(self.save_dir / "tb"))

    def add_scalar(self, name: str, value: float, iteration: int, group_name: str | None = None) -> None:
        key = f"{group_name}/{name}" if group_name else name
        self.writer.add_scalar(key, float(value), iteration)

    def close(self) -> None:
        self.writer.close()


class WandBPlatform(TrainPlatform):
    def __init__(self, save_dir: str | Path, name: str | None = None, config: dict | None = None,
                 project: str | None = None, entity: str | None = None, mode: str | None = None,
                 group: str | None = None, tags: list[str] | None = None):
        super().__init__(save_dir, name=name, config=config)
        import wandb  # type: ignore

        self._wandb = wandb
        api_key = _resolve_api_key("WANDB_API_KEY")
        if api_key:
            os.environ["WANDB_API_KEY"] = api_key
            wandb.login(key=api_key, relogin=False)

        cfg = config or {}
        algo = str(cfg.get("algo", "train"))
        lam = cfg.get("lam", 0.05)
        mu = cfg.get("mu", 0.01)
        mdl_cfg = cfg.get("model", {})
        mdl_label = mdl_cfg.get("model_name_or_path") or mdl_cfg.get("type", "policy")
        auto_tags = [algo, f"lam={lam:g}", f"mu={mu:g}", str(mdl_label)]
        if tags:
            auto_tags.extend(tags)

        proj_name = project or _resolve_api_key("WANDB_PROJECT") or os.getenv("WANDB_PROJECT", "SAGE")
        self.run = wandb.init(
            project=proj_name,
            entity=entity or os.getenv("WANDB_ENTITY") or None,
            name=self.name,
            group=group or cfg.get("group"),
            job_type=algo,
            tags=list(dict.fromkeys(auto_tags)),
            dir=str(self.save_dir),
            config=config,
            mode=mode or os.getenv("WANDB_MODE", "online"),
            reinit=True,
        )
        self.run_url = getattr(self.run, "url", None)
        if self.run_url:
            print(f"[wandb] Logging run '{self.name}' to project '{proj_name}': {self.run_url}", flush=True)

    def add_scalar(self, name: str, value: float, iteration: int, group_name: str | None = None) -> None:
        if not math.isfinite(float(value)):
            return
        key = f"{group_name}/{name}" if group_name else name
        self._wandb.log({key: float(value), "global_step": iteration})

    def add_scalars(self, scalars: dict[str, float], iteration: int, group_name: str | None = None) -> None:
        payload: dict[str, Any] = {}
        for k, v in scalars.items():
            if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                key = f"{group_name}/{k}" if group_name else k
                payload[key] = float(v)
        if payload:
            step_axis = "epoch" if group_name in ("train", "val") else "global_step"
            payload[step_axis] = iteration
            self._wandb.log(payload)

    def add_table(self, name: str, columns: list[str], rows: list[list[Any]]) -> None:
        if self.run is not None and rows:
            tbl = self._wandb.Table(columns=columns, data=rows)
            self._wandb.log({name: tbl})

    def add_summary(self, summary: dict[str, Any]) -> None:
        if self.run is not None:
            for k, v in summary.items():
                if isinstance(v, (int, float, str, bool)):
                    self.run.summary[k] = v

    def close(self) -> None:
        if self.run is not None:
            self.run.finish()


class CompositePlatform(TrainPlatform):
    def __init__(self, save_dir: str | Path, platforms: list[TrainPlatform], name: str | None = None):
        super().__init__(save_dir, name=name)
        self.platforms = platforms
        for p in platforms:
            if p.run_url:
                self.run_url = p.run_url
                break

    def add_scalar(self, name: str, value: float, iteration: int, group_name: str | None = None) -> None:
        for p in self.platforms:
            p.add_scalar(name, value, iteration, group_name=group_name)

    def add_scalars(self, scalars: dict[str, float], iteration: int, group_name: str | None = None) -> None:
        for p in self.platforms:
            p.add_scalars(scalars, iteration, group_name=group_name)

    def add_table(self, name: str, columns: list[str], rows: list[list[Any]]) -> None:
        for p in self.platforms:
            p.add_table(name, columns, rows)

    def add_summary(self, summary: dict[str, Any]) -> None:
        for p in self.platforms:
            p.add_summary(summary)

    def report_args(self, args: dict[str, Any], name: str = "config") -> None:
        for p in self.platforms:
            p.report_args(args, name=name)

    def close(self) -> None:
        for p in self.platforms:
            p.close()


def build_platform(save_dir: str | Path, cfg: dict | None = None, name: str | None = None) -> TrainPlatform:
    cfg = cfg or {}
    log_cfg = cfg.get("logging", {})
    backends = log_cfg.get("backends", ["jsonl"])
    if isinstance(backends, str):
        backends = [backends]
    plats: list[TrainPlatform] = []
    for b in backends:
        b = b.lower()
        if b in ("none", "no"):
            continue
        if b == "jsonl":
            plats.append(JsonlPlatform(save_dir, name=name, config=cfg))
        elif b == "tensorboard":
            plats.append(TensorboardPlatform(save_dir, name=name, config=cfg))
        elif b == "wandb":
            plats.append(
                WandBPlatform(
                    save_dir, name=name, config=cfg,
                    project=log_cfg.get("wandb_project", "SAGE"),
                    entity=log_cfg.get("wandb_entity"),
                    mode=log_cfg.get("wandb_mode"),
                    group=log_cfg.get("wandb_group"),
                    tags=log_cfg.get("wandb_tags"),
                )
            )
        else:
            raise ValueError(f"unknown logging backend {b!r}")
    if not plats:
        return NoPlatform(save_dir, name=name, config=cfg)
    if len(plats) == 1:
        return plats[0]
    return CompositePlatform(save_dir, plats, name=name)
