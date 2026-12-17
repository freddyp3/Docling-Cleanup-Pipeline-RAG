"""CLI for figure filtering v1.

python -m src.filtering features [--split dev|test|all] [--out CSV]
python -m src.filtering analyze --category header_footer|logo|other|decorative|all [--features CSV] [--out DIR]
python -m src.filtering train --split dev [--model PATH]
python -m src.filtering figures --split dev|test|all [--input DIR] [--out DIR] [--cv company] [--model PATH]
python -m src.filtering errors --stage DIR --split dev [--out CSV]
python -m src.filtering tune --split dev [--out DIR]
python -m src.filtering ablate --split dev [--out DIR]
python -m src.filtering cutoffs --stage DIR --split dev|test [--out CSV]

The model is saved to and read from models/filter_v1.json in the repo (--model FILE to change it; with another --data
folder it's <data>/models/ instead, so a trial run can't overwrite the real model).
Common options: --data DIR (default benchmark_data), --splits FILE (default splits.json).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark.figures import load_splits

from . import apply, model, tuning
from .analysis import run as run_analysis
from .features import CATEGORY_FEATURES, dump

REPO = Path(__file__).resolve().parents[2]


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
    t = sub.add_parser("train", help="fit the per-category models on a split, write the model JSON")
    t.add_argument("--split", choices=("dev",), default="dev", help="models are trained on dev only")
    t.add_argument("--model", type=Path, default=None, help="default: models/filter_v1.json")
    g = sub.add_parser("figures", help="apply the models: one DoclingDocument JSON per doc")
    g.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    g.add_argument("--input", default="01_raw_docling", help="stage folder under --data to read and copy")
    g.add_argument("--out", type=Path, default=None, help="default: <data>/04_filter_v1")
    g.add_argument("--cv", choices=("company",), default=None, help="dev only: leave-one-company-out predictions")
    g.add_argument("--model", type=Path, default=None, help="default: models/filter_v1.json")
    e = sub.add_parser("errors", help="every FP, FN and wrong category of a stage, as a CSV")
    e.add_argument("--stage", required=True, help="stage folder, relative to --data or absolute")
    e.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    e.add_argument("--out", type=Path, default=None, help="default: <stage>/errors_<split>.csv")
    for name, desc, default in (
        ("tune", "sweep the decision thresholds on the dev out-of-fold probabilities", "tuning"),
        ("ablate", "rerun dev cross-validation with feature groups dropped", "ablation"),
    ):
        x = sub.add_parser(name, help=desc)
        x.add_argument("--split", choices=("dev",), default="dev", help="dev only: never run on test")
        x.add_argument("--out", type=Path, default=None, help=f"default: <data>/features/{default}/")
    k = sub.add_parser("cutoffs", help="recall and false positive rate per cutoff, from a stage's saved probabilities")
    k.add_argument("--stage", required=True, help="stage folder with a predictions CSV, relative to --data or absolute")
    k.add_argument("--split", choices=("dev", "test"), default="dev")
    k.add_argument("--out", type=Path, default=None, help="default: <stage>/cutoffs_<split>.csv")

    args = ap.parse_args()
    home = REPO if args.data.resolve() == REPO / "benchmark_data" else args.data
    model_path = getattr(args, "model", None) or home / "models" / f"{model.MODEL_NAME}.json"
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
    elif args.cmd == "train":
        model.train(args.data, load_splits(args.splits)[args.split], model_path)
    elif args.cmd == "figures":
        if args.cv and args.split != "dev":
            ap.error("--cv is for the dev split only")
        if args.cv and args.model:
            ap.error("--model can't be used with --cv: cross-validation trains its own fold models")
        apply.figures(
            args.data, args.split, load_splits(args.splits)[args.split], args.input,
            args.out or args.data / "04_filter_v1", model_path, args.cv,
        )  # fmt: skip
    elif args.cmd in ("errors", "cutoffs"):
        stage = Path(args.stage) if Path(args.stage).is_absolute() else args.data / args.stage
        run = apply.errors if args.cmd == "errors" else tuning.cutoffs
        run(args.data, stage, load_splits(args.splits)[args.split], args.out or stage / f"{args.cmd}_{args.split}.csv")
    elif args.cmd == "tune":
        tuning.tune(args.data, load_splits(args.splits)[args.split], args.out or args.data / "features" / "tuning")
    elif args.cmd == "ablate":
        tuning.ablate(args.data, load_splits(args.splits)[args.split], args.out or args.data / "features" / "ablation")


if __name__ == "__main__":
    main()
