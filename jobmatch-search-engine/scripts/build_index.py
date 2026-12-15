"""CLI entry point: python scripts/build_index.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobsearch.index import build  # noqa: E402

if __name__ == "__main__":
    stats = build()
    print("\n=== Index build stats ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
