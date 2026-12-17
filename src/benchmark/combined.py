"""One command: score figure filtering, caption correction and table merging on every pipeline stage.

    python -m src.benchmark.combined --split dev

It calls `figures.run`, `captions.run` and `tables.run` unchanged, so its numbers equal the three separate
runs. It prints one table per method and writes `combined_<split>_summary.csv` (one row per method and stage)
next to the three benchmarks' own CSVs. Table pairs without a decision are skipped (`decided_only`).
"""

import argparse
import csv
from pathlib import Path

from . import captions, figures, tables

REPO = Path(__file__).resolve().parents[2]

# The stage folders each method is scored on. To score a new stage, add its folder here.
# Figure filtering writes dev (out-of-fold) and test (final model) to different folders.
STAGES = {
    "dev": {
        "figures": ["01_raw_docling", "02_post_processed", "04_filter_v1", "07_pipeline"],
        "captions": ["01_raw_docling", "02_post_processed", "05_caption_v1", "05_caption_v2", "07_pipeline"],
        "tables": ["02_post_processed", "06_merge_v1", "07_pipeline"],
    },
    "test": {
        "figures": ["01_raw_docling", "02_post_processed", "04_filter_v1_test", "07_pipeline"],
        "captions": ["01_raw_docling", "02_post_processed", "05_caption_v1", "05_caption_v2", "07_pipeline"],
        "tables": ["02_post_processed", "06_merge_v1", "07_pipeline"],
    },
}

# The printed table of each method: heading, what the numbers mean, columns.
REPORT = {
    "figures": (
        "Figure filtering",
        "n = reviewed pictures, positive = removed, fpr = share of the real figures that was removed by mistake",
        ["stage", "n", "precision", "recall", "f1", "fpr", "accuracy"],
    ),
    "captions": (
        "Caption correction",
        "n = real figures, accuracy = (correct + correct_none) / n",
        ["stage", "n", *captions.OUTCOMES, "accuracy"],
    ),
    "tables": (
        "Table merging",
        "n = decided table pairs, positive = merged, fpr = share of the separate pairs that was merged by mistake,\n"
        "chain_accuracy = share of the multi-page tables put together exactly",
        ["stage", "n", "precision", "recall", "f1", "fpr", "chain_accuracy"],
    ),
}
CSV_COLUMNS = ["benchmark", "split", "stage", "n", "precision", "recall", "f1", "fpr", "accuracy", *captions.OUTCOMES,
               "chain_accuracy"]


def check_stages(data_dir: Path, stages: dict[str, list[str]]) -> None:
    """Stop before scoring anything if a stage folder is missing, and name every missing one."""
    folders = [(method, data_dir / name) for method, names in stages.items() for name in names]
    missing = [f"  {method}: {folder}" for method, folder in folders if not folder.is_dir()]
    if missing:
        raise SystemExit("\n".join(["stage folder not found (run the method first, or change STAGES in combined.py):", *missing]))


def summary_row(method: str, split: str, result) -> dict:
    """One stage of one method: the benchmark's own numbers as {column: value}."""
    c = result.overall
    if method == "captions":
        numbers = {**{o: c.counts[o] for o in captions.OUTCOMES}, "accuracy": c.accuracy}
    else:
        numbers = c.metrics()
    return {"benchmark": method, "split": split, "stage": result.stage, "n": c.n, **numbers}


def fmt(x) -> str:
    return str(x) if isinstance(x, (str, int)) else figures.fmt(x)


def format_table(rows: list[dict], cols: list[str]) -> str:
    """Plain-text table: stage names on the left, numbers right-aligned under their column name."""
    cells = [cols, *([fmt(r[c]) for c in cols] for r in rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(cols))]
    line = lambda row: row[0].ljust(widths[0]) + "".join("  " + v.rjust(w) for v, w in zip(row[1:], widths[1:]))
    return "\n".join([line(cols), "-" * len(line(cols)), *(line(row) for row in cells[1:])])


def write_summary(out_dir: Path, split: str, rows: list[dict]) -> Path:
    path = out_dir / f"combined_{split}_summary.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def run(
    data_dir: Path,
    splits_path: Path,
    split: str,
    out_dir: Path,
    gt_dir: Path | None = None,
    stages: dict[str, list[str]] | None = None,
    log=print,
) -> list[dict]:
    """gt_dir: annotations folder for figures and captions. stages: {method: stage folders}, default STAGES[split]."""
    if stages is None:
        if split not in STAGES:
            raise SystemExit("figure filtering v1 has separate dev and test outputs; use --split dev or --split test")
        stages = STAGES[split]
    check_stages(data_dir, stages)

    own_report: list[str] = []  # what the three benchmarks print themselves; only their "[csv] path" lines are shown
    common = dict(data_dir=data_dir, splits_path=splits_path, split=split, out_dir=out_dir, log=own_report.append)
    results = {
        "figures": figures.run(stages=stages["figures"], gt_dir=gt_dir, **common),
        "captions": captions.run(stages=stages["captions"], gt_dir=gt_dir, **common),
        "tables": tables.run(stages=stages["tables"], decided_only=True, **common),
    }
    rows = [summary_row(method, split, r) for method, stage_results in results.items() for r in stage_results]

    log(f"Combined benchmark, split = {split}\n")
    for method, (heading, meaning, cols) in REPORT.items():
        log(f"{heading}\n{meaning}\n")
        log(format_table([r for r in rows if r["benchmark"] == method], cols) + "\n")
    for line in own_report:
        if line.startswith("[csv]"):
            log(line)
    log(f"[csv] {write_summary(out_dir, split, rows)}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.benchmark.combined", description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=list(STAGES), default="dev")
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--splits", type=Path, default=REPO / "splits.json")
    ap.add_argument("--gt", type=Path, default=None, help="annotations folder for figures and captions "
                    "(default: <data>/03_manual_refined/annotations); table labels: always <data>/03_manual_refined/tables")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "combined")
    a = ap.parse_args()
    run(a.data, a.splits, a.split, a.out, a.gt)


if __name__ == "__main__":
    main()
