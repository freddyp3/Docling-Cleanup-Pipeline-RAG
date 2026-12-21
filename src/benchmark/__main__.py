import argparse
from pathlib import Path

from . import captions, figures, tables

REPO = Path(__file__).resolve().parents[2]


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument(
        "--stage",
        action="append",
        dest="stages",
        metavar="DIR",
        help="stage folder of DoclingDocument JSONs, relative to --data or absolute; repeatable "
        f"(default: {' '.join(figures.DEFAULT_STAGES)})",
    )
    p.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    p.add_argument("--splits", type=Path, default=REPO / "splits.json")
    p.add_argument("--gt", type=Path, default=None, help="ground-truth folder (default: <data>/03_manual_refined/annotations; tables: <data>/03_manual_refined/tables)")
    p.add_argument("--out", type=Path, default=None, help="CSV folder (default: <data>/benchmark_results)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_common_args(sub.add_parser("figures", help="figure filtering: precision / recall / F1 / false positive rate / accuracy"))
    add_common_args(sub.add_parser("captions", help="caption assignment: correct / wrong / missing / extra / correct_none, accuracy"))

    tp = sub.add_parser("tables", help="table merging: precision / recall / F1 / false positive rate on pairs, chain accuracy")
    add_common_args(tp)
    tp.add_argument("--decided-only", action="store_true", help="score only pairs with a decision; skip undecided / on-hold pairs")

    cp = sub.add_parser("cascade", help="model cascade: agreement with the reviewers with and without it, pictures per tier")
    cp.add_argument("--split", choices=["dev", "test"], default="dev")
    cp.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    cp.add_argument("--splits", type=Path, default=REPO / "splits.json")
    cp.add_argument("--out", type=Path, default=REPO / "results" / "cascade", help="folder of the CSVs and the remembered answers")

    args = ap.parse_args()
    if args.cmd == "cascade":
        from . import cascade  # here: the other benchmarks need neither the settings nor the cascade's packages

        cascade.run(data_dir=args.data, splits_path=args.splits, split=args.split, out_dir=args.out)
        return
    module = {"figures": figures, "captions": captions, "tables": tables}[args.cmd]
    extra = {"decided_only": args.decided_only} if args.cmd == "tables" else {}
    module.run(
        data_dir=args.data,
        splits_path=args.splits,
        split=args.split,
        stages=args.stages or list(module.DEFAULT_STAGES),
        out_dir=args.out or args.data / "benchmark_results",
        gt_dir=args.gt,
        **extra,
    )


if __name__ == "__main__":
    main()
