"""CLI for figure filtering v1.

python -m src.filtering features [--split dev|test|all] [--out CSV]
python -m src.filtering analyze --category header_footer|logo|other|decorative|all [--features CSV] [--out DIR]

Common options: --data DIR (default benchmark_data), --splits FILE (default splits.json).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark.figures import load_splits

from .analysis import run as run_analysis
from .features import CATEGORY_FEATURES, dump


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.filtering", description="Figure filtering v1")
    ap.add_argument("--data", type=Path, default=Path("benchmark_data"), help="folder with 01_raw_docling and 03_manual_refined")
    ap.add_argument("--splits", type=Path, default=Path("splits.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features", help="write one row of features per picture to a CSV")
    f.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    f.add_argument("--out", type=Path, default=None, help="default: <data>/features/<split>_features.csv")
    a = sub.add_parser("analyze", help="per-category feature report from the features CSV")
    a.add_argument("--category", choices=(*CATEGORY_FEATURES, "all"), required=True)
    a.add_argument("--features", type=Path, default=None, help="default: <data>/features/dev_features.csv")
    a.add_argument("--out", type=Path, default=None, help="default: <data>/features/analysis/")

    args = ap.parse_args()
    if args.cmd == "features":
        docs = load_splits(args.splits)[args.split]
        dump(args.data, docs, args.out or args.data / "features" / f"{args.split}_features.csv")
    elif args.cmd == "analyze":
        cats = list(CATEGORY_FEATURES) if args.category == "all" else [args.category]
        for cat in cats:
            run_analysis(
                args.features or args.data / "features" / "dev_features.csv",
                cat,
                args.out or args.data / "features" / "analysis",
            )


if __name__ == "__main__":
    main()
