"""Per-category feature analysis for figure filtering v1.

Reads the feature dump (features.py) and, for one category's features, writes a report:
- how each feature is spread per label (quantiles), and
- how well each feature separates the category from every other picture on its own: the best
  single cutoff and its balanced accuracy (the average of "share of the category caught" and
  "share of the rest correctly left out"; 50% = no better than a coin flip, 100% = perfect).

It describes the features; picking them stays a human decision.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CATEGORY_FEATURES, KEYWORDS

LABELS = ["header_footer", "logo", "other", "decorative", "none"]
QUANTILES = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
MAX_CANDIDATES = 400  # cutoffs tried per feature (all distinct values, or this many quantiles)
N_EXAMPLES = 20  # misses / false catches listed for the strongest feature


@dataclass
class Cut:
    feature: str
    side: str  # "<=" or ">=": the category is predicted on this side of the cutoff
    value: float
    balanced_acc: float
    caught: int  # pictures of the category on the predicted side
    total: int
    others_caught: int  # pictures of other labels on the predicted side (false catches)
    others_total: int


def category_columns(category: str, header: list[str]) -> list[str]:
    """The category's features that are in the CSV; the keyword placeholder becomes every kw_ column."""
    out: list[str] = []
    for f in CATEGORY_FEATURES[category]:
        out.extend([c for c in header if c.startswith("kw_")] if f == KEYWORDS else [f])
    return [c for c in out if c in header]


def best_cut(feature: str, values: np.ndarray, pos: np.ndarray) -> Cut:
    """The single cutoff (either direction) with the highest balanced accuracy for pos vs the rest."""
    distinct = np.unique(values)
    cands = distinct if len(distinct) <= MAX_CANDIDATES else np.unique(np.quantile(values, np.linspace(0, 1, MAX_CANDIDATES + 1)))
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    best: Cut | None = None
    for c in cands:
        for side in ("<=", ">="):
            pred = values <= c if side == "<=" else values >= c
            tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
            ba = (tp / n_pos + (n_neg - fp) / n_neg) / 2 if n_pos and n_neg else 0.5
            if best is None or ba > best.balanced_acc + 1e-12:
                best = Cut(feature, side, float(c), ba, tp, n_pos, fp, n_neg)
    assert best is not None
    return best


def analyze(df: pd.DataFrame, category: str) -> dict:
    df = df[df["label"].isin(LABELS)]  # pictures without a decision are left out
    feats = category_columns(category, list(df.columns))
    pos = (df["label"] == category).to_numpy()
    cuts = sorted(
        (best_cut(f, df[f].to_numpy(dtype=float), pos) for f in feats), key=lambda c: (-c.balanced_acc, c.feature)
    )
    quantiles = {
        f: {lab: df.loc[df["label"] == lab, f].quantile(QUANTILES).tolist() for lab in LABELS if (df["label"] == lab).any()}
        for f in feats
    }
    top = cuts[0] if cuts else None
    missed, false_caught = pd.DataFrame(), pd.DataFrame()
    if top is not None:
        v = df[top.feature]
        pred = v <= top.value if top.side == "<=" else v >= top.value
        cols = ["doc", "page", "ref", "label", top.feature]
        missed = df.loc[pos & ~pred, cols].head(N_EXAMPLES)
        false_caught = df.loc[~pos & pred, cols].head(N_EXAMPLES)
    return {
        "category": category,
        "counts": {lab: int((df["label"] == lab).sum()) for lab in LABELS},
        "features": feats,
        "cuts": cuts,
        "quantiles": quantiles,
        "top": top,
        "missed": missed,
        "false_caught": false_caught,
    }


def _num(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() and abs(x) >= 10 else f"{x:.4g}"


def _short(doc: str) -> str:
    return doc[:40]


def write_report(res: dict, out_dir: Path, source: Path) -> tuple[Path, Path]:
    cat = res["category"]
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv_path = out_dir / f"{cat}_analysis.md", out_dir / f"{cat}_cuts.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "side", "cutoff", "balanced_acc", "caught", "total", "others_caught", "others_total"])
        for c in res["cuts"]:
            w.writerow([c.feature, c.side, c.value, round(c.balanced_acc, 4), c.caught, c.total, c.others_caught, c.others_total])

    counts = res["counts"]
    lines = [
        f"# T1.2 feature analysis: {cat}",
        "",
        f"Made by `python -m src.filtering analyze --category {cat}` from `{source}`. "
        "Feature definitions: `src/filtering/features.py`.",
        "",
        "Pictures per label: " + " · ".join(f"{lab} {counts[lab]:,}" for lab in LABELS) + ".",
        "",
        f"## Each feature on its own: {cat} vs everything else",
        "",
        "Best single cutoff per feature. Balanced accuracy = average of the share of "
        f"{cat} pictures the cutoff catches and the share of other pictures it correctly leaves out "
        "(50% = coin flip). A feature can still help in combination even if it is weak alone.",
        "",
        "| Feature | Cutoff | Balanced accuracy | Caught | False catches |",
        "|---|---|---|---|---|",
    ]
    for c in res["cuts"]:
        lines.append(
            f"| `{c.feature}` | {c.side} {_num(c.value)} | {c.balanced_acc:.1%} | {c.caught:,} / {c.total:,} | {c.others_caught:,} / {c.others_total:,} |"
        )
    lines += ["", "## Medians per label", "", "| Feature | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    q_med = QUANTILES.index(0.5)
    for f in res["features"]:
        qs = res["quantiles"][f]
        lines.append(f"| `{f}` | " + " | ".join(_num(qs[lab][q_med]) if lab in qs else "–" for lab in LABELS) + " |")
    lines += [
        "",
        "## Spread per label (5% / 25% / 50% / 75% / 95%)",
        "",
        "| Feature | Label | 5% | 25% | 50% | 75% | 95% |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in res["features"]:
        for lab in (cat, *[x for x in LABELS if x != cat]):
            if lab in res["quantiles"][f]:
                q = res["quantiles"][f][lab]
                lines.append(f"| `{f}` | {lab} | " + " | ".join(_num(v) for v in q[1:6]) + " |")
    top = res["top"]
    if top is not None:
        for title, frame in (
            (f"{cat} pictures the strongest feature (`{top.feature}` {top.side} {_num(top.value)}) misses", res["missed"]),
            (f"Other pictures it wrongly catches", res["false_caught"]),
        ):
            lines += ["", f"## {title} (first {N_EXAMPLES})", ""]
            if frame.empty:
                lines.append("None.")
                continue
            lines += ["| Doc | Page | Ref | Label | Value |", "|---|---|---|---|---|"]
            for _, r in frame.iterrows():
                lines.append(f"| {_short(r['doc'])} | {r['page']} | `{r['ref']}` | {r['label']} | {_num(r[top.feature])} |")
    md.write_text("\n".join(lines) + "\n")
    return md, csv_path


def run(features_csv: Path, category: str, out_dir: Path, log=print) -> tuple[Path, Path]:
    df = pd.read_csv(features_csv)
    res = analyze(df, category)
    md, csv_path = write_report(res, out_dir, features_csv)
    log(f"[analyze] {category}: {len(res['features'])} features -> {md}")
    return md, csv_path
