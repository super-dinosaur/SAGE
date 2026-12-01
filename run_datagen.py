#!/usr/bin/env python3
"""Top-level DataTree CLI entry point (equivalent to running `python3 -m commtree` inside SAGE/)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from commtree.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
