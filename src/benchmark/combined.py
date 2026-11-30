"""One command: run the figure and caption benchmarks on every pipeline stage.

    python -m src.benchmark.combined --split dev

Figure stages: raw Docling, 02, filtering v1.
Caption stages: raw Docling, 02, caption correction v1.
It reuses `figures.run` and `captions.run` unchanged, prints one summary table
and writes `combined_<split>_summary.csv` next to the two benchmarks' own CSVs.
"""

import argparse
import csv
from pathlib import Path

from . import captions, figures

REPO = Path(__file__).resolve().parents[2]

# Filtering v1 writes dev (out-of-fold) and test (final model) to different folders.
FIGURE_STAGES = {
    "dev": ["01_raw_docling", "02_post_processed", "04_filter_v1"],
    "test": ["01_raw_docling", "02_post_processed", "04_filter_v1_test"],
}
CAPTION_STAGES = ["01_raw_docling", "02_post_processed", "05_caption_v1"]

COLUMNS = ["benchmark", "split", "stage", "n", "precision", "recall", "f1", "accuracy",
           *captions.OUTCOMES]


def summary_rows(split: str, fig_results: list, cap_results: list) -> list[dict]:
    rows = []
    for r in fig_results:
        m = r.overall.metrics()
        rows.append({"benchmark": "figures", "split": split, "stage": r.stage, "n": r.overall.n,
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "accuracy": m["accuracy"]})
    for r in cap_results:
        rows.append({"benchmark": "captions", "split": split, "stage": r.stage, "n": r.overall.n,
                     "accuracy": r.overall.accuracy,
                     **{o: r.overall.counts[o] for o in captions.OUTCOMES}})
    return rows


def fmt(x) -> str:
    return "—" if x is None or x == "" else f"{x:.3f}" if isinstance(x, float) else str(x)


def format_table(rows: list[dict]) -> str:
    cols = ["benchmark", "stage", "n", "precision", "recall", "f1", "accuracy", *captions.OUTCOMES]
    cells = [[fmt(r.get(c)) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    line = lambda vals: "  ".join(v.ljust(w) for v, w in zip(vals, widths)).rstrip()
    return "\n".join([line(cols), line(["-" * w for w in widths]), *(line(r) for r in cells)])


def write_summary(out_dir: Path, split: str, rows: list[dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"combined_{split}_summary.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def run(
    data_dir: Path,
    splits_path: Path,
    split: str,
    out_dir: Path,
    gt_dir: Path | None = None,
    figure_stages: list[str] | None = None,
    caption_stages: list[str] | None = None,
    log=print,
) -> list[dict]:
    if figure_stages is None:
        if split not in FIGURE_STAGES:
            raise SystemExit("figure filtering v1 has separate dev and test outputs; use --split dev or --split test")
        figure_stages = FIGURE_STAGES[split]
    quiet = lambda *_: None
    kwargs = dict(data_dir=data_dir, splits_path=splits_path, split=split, out_dir=out_dir,
                  gt_dir=gt_dir, log=quiet)
    fig = figures.run(stages=figure_stages, **kwargs)
    cap = captions.run(stages=caption_stages or CAPTION_STAGES, **kwargs)
    rows = summary_rows(split, fig, cap)
    log(f"Combined benchmark, split = {split}\n")
    log(format_table(rows))
    for p in [*(out_dir / f"figures_{split}_{s}.csv" for s in ("summary", "by_doc", "by_category")),
              *(out_dir / f"captions_{split}_{s}.csv" for s in ("summary", "by_doc", "by_picture")),
              write_summary(out_dir, split, rows)]:
        log(f"[csv] {p}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.benchmark.combined", description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--splits", type=Path, default=REPO / "splits.json")
    ap.add_argument("--gt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "combined")
    a = ap.parse_args()
    run(a.data, a.splits, a.split, a.out, a.gt)


if __name__ == "__main__":
    main()
