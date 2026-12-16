"""threshold sweep (tune) and feature ablation (ablate), dev only, and the cutoff curve (cutoffs).

tune and ablate use leave-one-company-out probabilities, computed exactly as `figures --split dev --cv company`
does (same folds, same fits, unrounded). cutoffs trains nothing: it reads the probabilities a stage already saved,
so it also works for test. All three score in memory with the benchmark's definitions
(src.benchmark.figures Counts / CategoryCounts); pass_on counts as kept.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.benchmark.figures import CategoryCounts, Counts, load_ground_truth
from src.review_tool import FURNITURE_CATEGORIES

from .apply import PREDICTIONS_CSV
from .features import load_keywords
from .model import (
    CATEGORIES,
    KEEP_BELOW,
    MARGIN,
    MIN_CONF,
    MODEL_FEATURES,
    CategoryModel,
    content_hashes,
    cv_folds,
    fit_category,
    load_features,
    training_rows,
)

MIN_CONF_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MARGIN_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
KEEP_BELOW_GRID = (0.3, 0.4, 0.5, 0.6)
CUTOFF_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05, 0.10 ... 0.95
N_TOP = 5  # settings listed per objective in the summary


# ---------- out-of-fold probabilities ----------


@dataclass
class OOF:
    """Probabilities of the reviewed pictures (out-of-fold on dev): p[i, j] = P(CATEGORIES[j]) for picture i."""

    keys: list[tuple[str, str]]  # (doc, ref)
    truth: np.ndarray  # labels
    p: np.ndarray


class CV:
    """Leave-one-company-out folds over a split, with per-category fold models cached by feature list."""

    def __init__(self, rows_by_doc: dict[str, list[dict]], gt: dict[str, dict[str, str]], content: dict[str, str] | None = None):
        self.rows_by_doc, self.gt = rows_by_doc, gt
        self.folds = cv_folds(list(rows_by_doc), content)
        self._train = [training_rows({d: rows_by_doc[d] for d in tr}, gt) for tr, _ in self.folds]
        self._cache: dict[tuple[str, tuple[str, ...]], list[CategoryModel]] = {}

    def models(self, category: str, feats: list[str]) -> list[CategoryModel]:
        key = (category, tuple(feats))
        if key not in self._cache:
            self._cache[key] = [fit_category(rows, labels, category, feats) for rows, labels in self._train]
        return self._cache[key]

    def oof(self, features: dict[str, list[str]] | None = None) -> OOF:
        feats = features or MODEL_FEATURES
        per_cat = {c: self.models(c, feats[c]) for c in CATEGORIES}
        keys, truth, probs = [], [], []
        for i, (_, held) in enumerate(self.folds):
            for d in held:
                lab = self.gt.get(d, {})
                rows = [r for r in self.rows_by_doc[d] if lab.get(r["ref"])]
                if not rows:
                    continue
                probs.append(np.column_stack([per_cat[c][i].proba(rows) for c in CATEGORIES]))
                keys += [(d, r["ref"]) for r in rows]
                truth += [lab[r["ref"]] for r in rows]
        p = np.vstack(probs) if probs else np.zeros((0, len(CATEGORIES)))
        return OOF(keys, np.array(truth, dtype=object), p)


def load_cv(data_dir: Path, docs: list[str], log=print) -> CV:
    keywords = load_keywords(data_dir)
    rows_by_doc = load_features(data_dir, docs, keywords, log=lambda *_: None)
    gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    cv = CV(rows_by_doc, gt, content_hashes(data_dir, docs))
    log(f"[cv] {len(docs)} docs, {len(cv.folds)} leave-one-group-out folds")
    return cv


# ---------- decision + scoring ----------


def decisions(p: np.ndarray, min_conf: dict, margin: dict, keep_below: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(top category index, removed, pass_on) per picture; same rule as model.decide (ties: CATEGORIES order)."""
    order = np.argsort(-p, axis=1, kind="stable")
    top, second = order[:, 0], order[:, 1]
    rows = np.arange(len(p))
    p_top, p_second = p[rows, top], p[rows, second]
    mc_all = np.array([min_conf[c] for c in CATEGORIES])
    mc, mg = mc_all[top], np.array([margin[c] for c in CATEGORIES])[top]
    removed = (p_top >= mc) & ((p_top - p_second >= mg) | (p_second >= mc_all[second]))
    pass_on = ~removed & (p_top >= keep_below)
    return top, removed, pass_on


def _f1(p: float | None, r: float | None) -> float:
    return 2 * p * r / (p + r) if p and r else 0.0


def score(oof: OOF, min_conf: dict, margin: dict, keep_below: float) -> dict:
    """The benchmark's overall and per-category counts, plus category-correct recall / F1 and pass_on."""
    top, removed, pass_on = decisions(oof.p, min_conf, margin, keep_below)
    pred_cat = np.array(CATEGORIES, dtype=object)[top]
    should = np.isin(oof.truth, FURNITURE_CATEGORIES)
    c = Counts(
        tp=int((should & removed).sum()),
        fp=int((~should & removed).sum()),
        fn=int((should & ~removed).sum()),
        tn=int((~should & ~removed).sum()),
    )
    m = c.metrics()
    out = {"tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn, "P": m["precision"], "R": m["recall"], "F1": m["f1"]}
    cat_f1 = []
    for cat in CATEGORIES:
        is_c = oof.truth == cat
        cc = CategoryCounts(
            support=int(is_c.sum()),
            removed=int((is_c & removed).sum()),
            predicted=int((removed & (pred_cat == cat)).sum()),
            predicted_correct=int((removed & (pred_cat == cat) & is_c).sum()),
        )
        bm = cc.metrics()
        r_cc = cc.predicted_correct / cc.support if cc.support else None
        out[f"{cat}_R"] = bm["recall"]  # benchmark recall: removed as any category
        out[f"{cat}_P"] = bm["precision"]
        out[f"{cat}_Rcc"] = r_cc  # category-correct recall: removed as this category
        out[f"{cat}_F1cc"] = _f1(bm["precision"], r_cc)
        cat_f1.append(out[f"{cat}_F1cc"])
    out["mean_cat_F1"] = float(np.mean(cat_f1))
    out["pass_on"] = int(pass_on.sum())
    return out


def _fmt(x) -> str:
    if x is None:
        return "—"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


# ---------- tune ----------

OBJECTIVES = {"F1": "overall removal F1", "mean_cat_F1": "mean of per-category F1 (category-correct)"}


def sweep(oof: OOF) -> list[dict]:
    """Default row; keep_below grid (others default); per category its (min_conf, margin) grid, others default."""

    def row(varied: str, mc: dict, mg: dict, kb: float) -> dict:
        setting = {"varied": varied}
        for c in CATEGORIES:
            setting[f"{c}_min_conf"], setting[f"{c}_margin"] = mc[c], mg[c]
        setting["keep_below"] = kb
        return {**setting, **score(oof, mc, mg, kb)}

    rows = [row("default", MIN_CONF, MARGIN, KEEP_BELOW)]
    rows += [row("keep_below", MIN_CONF, MARGIN, kb) for kb in KEEP_BELOW_GRID]
    for c in CATEGORIES:
        for mc in MIN_CONF_GRID:
            for mg in MARGIN_GRID:
                rows.append(row(c, {**MIN_CONF, c: mc}, {**MARGIN, c: mg}, KEEP_BELOW))
    return rows


def _rank_key(obj: str, r: dict, cat: str | None = None):
    """Best objective first; ties go to the setting closest to the defaults, then fewer pass_on."""
    cats = [cat] if cat else list(CATEGORIES)
    dist = sum(abs(r[f"{c}_min_conf"] - MIN_CONF[c]) + abs(r[f"{c}_margin"] - MARGIN[c]) for c in cats) + abs(r["keep_below"] - KEEP_BELOW)
    return (-(r[obj] or 0.0), round(dist, 6), r["pass_on"])


def best_settings(oof: OOF, rows: list[dict], obj: str) -> tuple[list[dict], dict]:
    """Top rows for the objective, and the combination of each category's best (min_conf, margin), scored."""
    top, seen = [], set()
    for r in sorted(rows, key=lambda r: _rank_key(obj, r)):
        sig = tuple(r[k] for k in ("tp", "fp", "fn", "mean_cat_F1", "pass_on"))  # same outcome: list only the closest to default
        if r["varied"] != "default" and sig not in seen:
            seen.add(sig)
            top.append(r)
        if len(top) == N_TOP:
            break
    mc, mg = dict(MIN_CONF), dict(MARGIN)
    for c in CATEGORIES:
        best = min((r for r in rows if r["varied"] == c), key=lambda r: _rank_key(obj, r, c))
        mc[c], mg[c] = best[f"{c}_min_conf"], best[f"{c}_margin"]
    combo = {"varied": f"combined best ({obj})"}
    for c in CATEGORIES:
        combo[f"{c}_min_conf"], combo[f"{c}_margin"] = mc[c], mg[c]
    combo["keep_below"] = KEEP_BELOW
    combo.update(score(oof, mc, mg, KEEP_BELOW))
    return top, combo


def _setting(r: dict) -> str:
    if r["varied"] in CATEGORIES:
        c = r["varied"]
        return f"{c}: min_conf {r[f'{c}_min_conf']}, margin {r[f'{c}_margin']}"
    if r["varied"] == "keep_below":
        return f"keep_below {r['keep_below']}"
    if r["varied"] == "default":
        return "default"
    return "; ".join(f"{c} {r[f'{c}_min_conf']}/{r[f'{c}_margin']}" for c in CATEGORIES)


def _table(rows: list[dict]) -> list[str]:
    head = "| Setting | TP | FP | FN | P | R | F1 | " + " | ".join(f"{c} R / P / F1" for c in CATEGORIES) + " | mean cat F1 | pass_on |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        cats = " | ".join(f"{_fmt(r[f'{c}_Rcc'])} / {_fmt(r[f'{c}_P'])} / {_fmt(r[f'{c}_F1cc'])}" for c in CATEGORIES)
        lines.append(
            f"| {_setting(r)} | {r['tp']} | {r['fp']} | {r['fn']} | {_fmt(r['P'])} | {_fmt(r['R'])} | {_fmt(r['F1'])} | {cats} | {_fmt(r['mean_cat_F1'])} | {r['pass_on']} |"
        )
    return lines


def tune(data_dir: Path, docs: list[str], out_dir: Path, log=print) -> tuple[Path, Path]:
    oof = load_cv(data_dir, docs, log).oof()
    rows = sweep(oof)
    csv_path, md = out_dir / "tuning_dev.csv", out_dir / "tuning_dev.md"
    _write_csv(csv_path, rows)
    lines = [
        "# Decision-threshold sweep on dev (leave-one-company-out)",
        "",
        "Made by `python -m src.filtering tune --split dev`. pass_on counts as kept. Each category's "
        f"(min_conf, margin) is swept over {list(MIN_CONF_GRID)} x {list(MARGIN_GRID)} with the other categories at "
        "the current THRESHOLDS (" + ", ".join(f"{c} {MIN_CONF[c]}/{MARGIN[c]}" for c in CATEGORIES) + f", keep_below {KEEP_BELOW}); "
        f"keep_below over {list(KEEP_BELOW_GRID)} only moves pictures between keep and pass_on. "
        "Per category: R = category-correct recall (removed as that category), P = precision, F1 from those two. "
        "Ties: closest to the defaults first; settings with the same outcome are listed once. Not a choice of final values; "
        "the combined rows are picked and scored on the same dev data, so they are optimistic.",
        "",
        "## Current thresholds (`default` row)",
        "",
        *_table(rows[:1]),
    ]
    for obj, desc in OBJECTIVES.items():
        top, combo = best_settings(oof, rows, obj)
        lines += ["", f"## Objective: {desc} (`{obj}`)", "", f"Default, the top {N_TOP} single changes (distinct outcomes), then each category's best combined:", ""]
        lines += _table([rows[0], *top, combo])
    lines += ["", "## keep_below", "", *_table(rows[1 : 1 + len(KEEP_BELOW_GRID)])]
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n")
    log(f"[tune] {len(rows)} settings -> {csv_path}, {md}")
    return csv_path, md


# ---------- ablate ----------


def ablation_runs() -> list[tuple[str, dict[str, list[str]]]]:
    full = {c: list(f) for c, f in MODEL_FEATURES.items()}
    no_pairs = {c: [x for x in f if not x.startswith("pair_")] for c, f in full.items()}
    runs = [("full", full), ("no pairs (all categories)", no_pairs)]
    for c, feats in full.items():
        if any(x.startswith("pair_") for x in feats):
            runs.append((f"{c}: no pairs", {**full, c: no_pairs[c]}))
        for x in feats:
            runs.append((f"{c}: drop {x}", {**full, c: [y for y in feats if y != x]}))
    return runs


def ablate(data_dir: Path, docs: list[str], out_dir: Path, log=print) -> tuple[Path, Path]:
    cv = load_cv(data_dir, docs, log)
    rows = []
    for name, feats in ablation_runs():
        s = score(cv.oof(feats), MIN_CONF, MARGIN, KEEP_BELOW)
        rows.append({"run": name, **{k: s[k] for k in ("tp", "fp", "fn", "P", "R", "F1")},
                     **{f"{c}_{m}": s[f"{c}_{m}"] for c in CATEGORIES for m in ("R", "P")},
                     "mean_cat_F1": s["mean_cat_F1"], "pass_on": s["pass_on"]})  # fmt: skip
        log(f"[ablate] {name}: F1 {_fmt(s['F1'])}")
    full = rows[0]
    for r in rows:
        r["dF1"] = (r["F1"] or 0) - (full["F1"] or 0)
        r["dmean_cat_F1"] = r["mean_cat_F1"] - full["mean_cat_F1"]
    csv_path, md = out_dir / "ablation_dev.csv", out_dir / "ablation_dev.md"
    _write_csv(csv_path, rows)
    head = "| Run | TP | FP | FN | P | R | F1 | ΔF1 | " + " | ".join(f"{c} R / P" for c in CATEGORIES) + " | mean cat F1 | Δ | pass_on |"
    lines = [
        "# Feature ablation on dev (leave-one-company-out)",
        "",
        "Made by `python -m src.filtering ablate --split dev`, at the frozen THRESHOLDS (model.py). Per category R / P as in the "
        "benchmark (R = removed as any category, P = category precision); mean cat F1 uses category-correct recall.",
        "",
        head,
        "|" + "---|" * (head.count("|") - 1),
    ]
    for r in rows:
        cats = " | ".join(f"{_fmt(r[f'{c}_R'])} / {_fmt(r[f'{c}_P'])}" for c in CATEGORIES)
        lines.append(
            f"| {r['run']} | {r['tp']} | {r['fp']} | {r['fn']} | {_fmt(r['P'])} | {_fmt(r['R'])} | {_fmt(r['F1'])} | "
            f"{r['dF1']:+.3f} | {cats} | {_fmt(r['mean_cat_F1'])} | {r['dmean_cat_F1']:+.3f} | {r['pass_on']} |"
        )
    md.write_text("\n".join(lines) + "\n")
    log(f"[ablate] {len(rows)} runs -> {csv_path}, {md}")
    return csv_path, md


# ---------- cutoffs ----------


def load_saved(data_dir: Path, stage_dir: Path, docs: list[str]) -> OOF:
    """Labels and saved probabilities (the stage's predictions CSV, 4 decimals) of every reviewed picture of docs."""
    pred_csv = stage_dir / PREDICTIONS_CSV
    if not pred_csv.exists():
        raise SystemExit(f"missing predictions file: {pred_csv}")
    with pred_csv.open() as f:
        saved = {(r["doc"], r["ref"]): [float(r[f"p_{c}"]) for c in CATEGORIES] for r in csv.DictReader(f)}
    gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    labels = {(doc, ref): label for doc, truth in gt.items() for ref, label in truth.items()}
    missing = [k for k in labels if k not in saved]
    if missing:
        raise SystemExit(f"{pred_csv}: no prediction for {len(missing)} reviewed pictures, e.g. {missing[0]}")
    return OOF(list(labels), np.array(list(labels.values()), dtype=object), np.array([saved[k] for k in labels]))


def cutoff_rows(oof: OOF) -> list[dict]:
    """Remove vs keep at the frozen v1 cutoffs, then with the same cutoff (min_conf) for all four kinds.

    The margin rule stays as it is. fpr is the false positive rate: real figures wrongly removed / all real figures.
    """
    settings = [("v1", MIN_CONF)] + [(cut, {c: cut for c in CATEGORIES}) for cut in CUTOFF_GRID]
    rows = []
    for name, min_conf in settings:
        s = score(oof, min_conf, MARGIN, KEEP_BELOW)
        real_figures = s["fp"] + s["tn"]
        rows.append({
            "cutoff": name, "tp": s["tp"], "fp": s["fp"], "fn": s["fn"], "tn": s["tn"],
            "recall": s["R"], "fpr": s["fp"] / real_figures if real_figures else None, "precision": s["P"], "f1": s["F1"],
        })  # fmt: skip
    return rows


def cutoffs(data_dir: Path, stage_dir: Path, docs: list[str], out: Path, log=print) -> list[dict]:
    rows = cutoff_rows(load_saved(data_dir, stage_dir, docs))
    _write_csv(out, rows)
    v1 = rows[0]
    log(f"[cutoffs] {out}: {len(CUTOFF_GRID)} cutoffs + v1 (TP {v1['tp']}, FP {v1['fp']}, FN {v1['fn']}, TN {v1['tn']})")
    return rows
