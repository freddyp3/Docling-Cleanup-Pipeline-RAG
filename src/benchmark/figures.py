"""Figure filtering benchmark.

Ground truth: the review tool's decisions in 03_manual_refined/annotations/<doc>.json.
  furniture in FURNITURE_CATEGORIES -> should be removed (positive class), with that category
  furniture == "none"               -> should be kept
  no decision                       -> unreviewed, not scored

Prediction: a stage folder of DoclingDocument JSONs (01_raw_docling, 02_post_processed,
or a method's output). A picture counts as removed if content_layer == "furniture".
If the picture carries a classification annotation, its first class is the predicted
category (used for per-category precision).

False positive rate (fpr): of all real figures, the share that was wrongly removed = FP / (FP + TN).
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from src.review_tool import FURNITURE_CATEGORIES, NOT_FURNITURE

DEFAULT_STAGES = ("01_raw_docling", "02_post_processed")


# ---------- metrics ----------


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, truth: bool, pred: bool) -> None:
        if truth and pred:
            self.tp += 1
        elif pred:
            self.fp += 1
        elif truth:
            self.fn += 1
        else:
            self.tn += 1

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def metrics(self) -> dict[str, float | None]:
        """None means undefined (division by zero), e.g. precision when nothing was removed."""
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        f1_den = 2 * self.tp + self.fp + self.fn
        f1 = 2 * self.tp / f1_den if f1_den else None
        fpr = self.fp / (self.fp + self.tn) if self.fp + self.tn else None
        acc = (self.tp + self.tn) / self.n if self.n else None
        return {"precision": p, "recall": r, "f1": f1, "fpr": fpr, "accuracy": acc}


@dataclass
class CategoryCounts:
    support: int = 0  # ground-truth pictures of this category
    removed: int = 0  # of those, how many the stage removed (any category)
    predicted: int = 0  # pictures the stage labelled with this category
    predicted_correct: int = 0  # of those, how many really are this category

    def metrics(self) -> dict[str, float | None]:
        return {
            "recall": self.removed / self.support if self.support else None,
            "precision": self.predicted_correct / self.predicted if self.predicted else None,
            # right = removed as this very category, so this isn't computed from the recall above (removed as any category)
            "f1": 2 * self.predicted_correct / (self.predicted + self.support) if self.predicted + self.support else None,
        }


@dataclass
class StageResult:
    stage: str
    overall: Counts = field(default_factory=Counts)
    by_doc: dict[str, Counts] = field(default_factory=lambda: defaultdict(Counts))
    by_category: dict[str, CategoryCounts] = field(
        default_factory=lambda: {c: CategoryCounts() for c in FURNITURE_CATEGORIES}
    )
    has_categories: bool = False  # True if any removed picture carried a predicted category


# ---------- loading ----------


def load_splits(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text())
    return {"dev": data["dev"], "test": data["test"], "all": sorted(data["dev"] + data["test"])}


def load_ground_truth(ann_dir: Path, docs: list[str]) -> dict[str, dict[str, str]]:
    """{doc: {picture_ref: furniture value}} for reviewed pictures only."""
    gt: dict[str, dict[str, str]] = {}
    for doc in docs:
        f = ann_dir / f"{doc}.json"
        if not f.exists():
            continue
        pics = json.loads(f.read_text())["pictures"]
        decided = {ref: e["furniture"] for ref, e in pics.items() if e.get("furniture")}
        if decided:
            gt[doc] = decided
    return gt


def predicted_category(pic: dict) -> str | None:
    for a in pic.get("annotations", []):
        if a.get("kind") == "classification" and a.get("predicted_classes"):
            return a["predicted_classes"][0].get("class_name")
    return None


def load_predictions(stage_dir: Path, doc: str) -> dict[str, tuple[bool, str | None]]:
    """{picture_ref: (removed, predicted category)}"""
    f = stage_dir / f"{doc}.json"
    if not f.exists():
        raise SystemExit(f"missing prediction file: {f}")
    pics = json.loads(f.read_text())["pictures"]
    return {p["self_ref"]: (p.get("content_layer") == "furniture", predicted_category(p)) for p in pics}


# ---------- scoring ----------


def score_stage(stage: str, stage_dir: Path, gt: dict[str, dict[str, str]]) -> StageResult:
    res = StageResult(stage)
    for doc, truth in gt.items():
        preds = load_predictions(stage_dir, doc)
        for ref, label in truth.items():
            if ref not in preds:
                raise SystemExit(f"{stage}/{doc}: ground-truth picture {ref} not in prediction")
            removed, pred_cat = preds[ref]
            should_remove = label in FURNITURE_CATEGORIES
            res.overall.add(should_remove, removed)
            res.by_doc[doc].add(should_remove, removed)
            if should_remove:
                res.by_category[label].support += 1
                res.by_category[label].removed += removed
            if removed and pred_cat in res.by_category:
                res.has_categories = True
                res.by_category[pred_cat].predicted += 1
                res.by_category[pred_cat].predicted_correct += pred_cat == label
    return res


# ---------- output ----------


def fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def print_report(split: str, docs: list[str], gt: dict, results: list[StageResult], log=print) -> None:
    labels = Counter(v for d in gt.values() for v in d.values())
    n_reviewed = sum(labels.values())
    log(f"Split: {split} ({len(docs)} docs, {len(gt)} with ground truth, {n_reviewed} reviewed pictures)")
    log(
        "Ground truth: "
        + ", ".join(f"{c} {labels[c]}" for c in (*FURNITURE_CATEGORIES, NOT_FURNITURE))
        + "  (positive class = removed = any furniture category)"
    )
    log("")
    header = f"{'stage':<22}{'TP':>6}{'FP':>6}{'FN':>6}{'TN':>6}  {'P':>6} {'R':>6} {'F1':>6} {'FPR':>6} {'Acc':>6}"
    log(header)
    log("-" * len(header))
    for r in results:
        c, m = r.overall, r.overall.metrics()
        log(
            f"{r.stage:<22}{c.tp:>6}{c.fp:>6}{c.fn:>6}{c.tn:>6}  "
            f"{fmt(m['precision']):>6} {fmt(m['recall']):>6} {fmt(m['f1']):>6} {fmt(m['fpr']):>6} {fmt(m['accuracy']):>6}"
        )
    log("")
    log("By category (recall = share of that category the stage removed; precision and F1 only if the stage predicts categories)")
    header = f"{'stage':<22}{'category':<15}{'support':>8}  {'R':>6} {'P':>6} {'F1':>6}"
    log(header)
    log("-" * len(header))
    for r in results:
        for cat, cc in r.by_category.items():
            m = cc.metrics()
            p, f1 = (fmt(m["precision"]), fmt(m["f1"])) if r.has_categories else ("n/a", "n/a")
            log(f"{r.stage:<22}{cat:<15}{cc.support:>8}  {fmt(m['recall']):>6} {p:>6} {f1:>6}")


def write_csvs(out_dir: Path, split: str, results: list[StageResult]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    count_cols = ["tp", "fp", "fn", "tn"]
    metric_cols = ["precision", "recall", "f1", "fpr", "accuracy"]

    summary = out_dir / f"figures_{split}_summary.csv"
    with summary.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", *count_cols, *metric_cols])
        for r in results:
            m = r.overall.metrics()
            w.writerow([r.stage, *(getattr(r.overall, k) for k in count_cols), *(m[k] for k in metric_cols)])

    by_cat = out_dir / f"figures_{split}_by_category.csv"
    with by_cat.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "category", "support", "removed", "recall", "predicted", "predicted_correct", "precision", "f1"])
        for r in results:
            for cat, cc in r.by_category.items():
                m = cc.metrics()
                prec, f1 = (m["precision"], m["f1"]) if r.has_categories else (None, None)
                w.writerow([r.stage, cat, cc.support, cc.removed, m["recall"], cc.predicted, cc.predicted_correct, prec, f1])

    by_doc = out_dir / f"figures_{split}_by_doc.csv"
    with by_doc.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "doc", *count_cols, *metric_cols])
        for r in results:
            for doc, c in sorted(r.by_doc.items()):
                m = c.metrics()
                w.writerow([r.stage, doc, *(getattr(c, k) for k in count_cols), *(m[k] for k in metric_cols)])

    return [summary, by_cat, by_doc]


def run(
    data_dir: Path,
    splits_path: Path,
    split: str,
    stages: list[str],
    out_dir: Path,
    gt_dir: Path | None = None,
    log=print,
) -> list[StageResult]:
    docs = load_splits(splits_path)[split]
    gt = load_ground_truth(gt_dir or data_dir / "03_manual_refined" / "annotations", docs)
    if not gt:
        raise SystemExit(f"no reviewed pictures for split '{split}' yet; review some docs in the review tool first")

    results = []
    for stage in stages:
        stage_dir = Path(stage) if Path(stage).is_absolute() else data_dir / stage
        if not stage_dir.is_dir():
            raise SystemExit(f"stage folder not found: {stage_dir}")
        results.append(score_stage(stage_dir.name, stage_dir, gt))

    print_report(split, docs, gt, results, log)
    for p in write_csvs(out_dir, split, results):
        log(f"[csv] {p}")
    return results
