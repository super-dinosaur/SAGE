#!/usr/bin/env python3
"""Top-level policy evaluation & Pareto-sweep entry point."""
from __future__ import annotations

import json

from commtree.learning.runner import Runner, build_eval_argparser
from commtree.utils import load_config


def main(argv: list[str] | None = None) -> dict:
    args = build_eval_argparser().parse_args(argv)
    cfg = load_config(args.config)
    if args.run_dir:
        cfg.setdefault("data", {})["run_dir"] = args.run_dir
    if args.split_dir:
        cfg.setdefault("data", {})["split_dir"] = args.split_dir
    if args.lam is not None:
        cfg["lam"] = args.lam
    if args.mu is not None:
        cfg["mu"] = args.mu
    report = Runner(cfg).evaluate(
        checkpoint_path=args.checkpoint,
        out_dir=args.out,
        lams=args.lams,
        deterministic=not args.stochastic,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
