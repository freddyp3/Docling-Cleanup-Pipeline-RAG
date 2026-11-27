"""CLI: python -m src.filtering features [--split dev|test|all] [--data DIR] [--splits FILE] [--out CSV]"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark.figures import load_splits

from .features import dump


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.filtering", description="Figure filtering v1")
    ap.add_argument("--data", type=Path, default=Path("benchmark_data"), help="folder with 01_raw_docling and 03_manual_refined")
    ap.add_argument("--splits", type=Path, default=Path("splits.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features", help="write one row of features per picture to a CSV")
    f.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    f.add_argument("--out", type=Path, default=None, help="default: <data>/features/<split>_features.csv")

    args = ap.parse_args()
    if args.cmd == "features":
        docs = load_splits(args.splits)[args.split]
        dump(args.data, docs, args.out or args.data / "features" / f"{args.split}_features.csv")


if __name__ == "__main__":
    main()
