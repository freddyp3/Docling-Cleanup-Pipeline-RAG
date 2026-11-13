import argparse
from pathlib import Path

from . import figures

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fig = sub.add_parser("figures", help="figure filtering: precision / recall / F1 / accuracy on removed figures")
    fig.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    fig.add_argument(
        "--stage",
        action="append",
        dest="stages",
        metavar="DIR",
        help="stage folder of DoclingDocument JSONs, relative to --data or absolute; repeatable "
        f"(default: {' '.join(figures.DEFAULT_STAGES)})",
    )
    fig.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    fig.add_argument("--splits", type=Path, default=REPO / "splits.json")
    fig.add_argument("--gt", type=Path, default=None, help="annotations folder (default: <data>/03_manual_refined/annotations)")
    fig.add_argument("--out", type=Path, default=None, help="CSV folder (default: <data>/benchmark_results)")

    args = ap.parse_args()
    if args.cmd == "figures":
        figures.run(
            data_dir=args.data,
            splits_path=args.splits,
            split=args.split,
            stages=args.stages or list(figures.DEFAULT_STAGES),
            out_dir=args.out or args.data / "benchmark_results",
            gt_dir=args.gt,
        )


if __name__ == "__main__":
    main()
