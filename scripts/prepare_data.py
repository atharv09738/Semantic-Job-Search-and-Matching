"""CLI entry point: python scripts/prepare_data.py [--input path] [--sample N]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobsearch.prepare import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="path to raw postings csv/parquet")
    ap.add_argument("--sample", type=int, default=None, help="rows to keep after dedup")
    ap.add_argument("--out", default=None, help="output parquet path")
    args = ap.parse_args()
    prepare(in_path=args.input, out_path=args.out, sample_size=args.sample)


if __name__ == "__main__":
    main()
