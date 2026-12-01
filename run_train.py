#!/usr/bin/env python3
"""Top-level training entry point (modeled after InterMimic's ``intermimic/run.py``)."""
from __future__ import annotations

import json

from commtree.learning.runner import Runner, apply_train_overrides, build_train_argparser
from commtree.utils import load_config


def main(argv: list[str] | None = None) -> dict:
    args = build_train_argparser().parse_args(argv)
    cfg = apply_train_overrides(load_config(args.config), args)
    res = Runner(cfg).train()
    print(json.dumps({
        "algo": res.get("algo"),
        "best_checkpoint": res.get("best_checkpoint") or res.get("final_checkpoint"),
        "best_metric": res.get("best_metric"),
        "final_val": res.get("final_val"),
    }, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
