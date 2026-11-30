"""Figure filtering v1 models (plan T3.1-T3.3).

One logistic regression per furniture category, one-vs-rest (category c vs every other label,
`none` included), on the category's MODEL_FEATURES after standardising. Features come from
01_raw_docling only (features.doc_rows with no labels); labels from 03_manual_refined are used
only as the training target.

The fitted models are saved as JSON (no pickle) and applied with numpy, so prediction needs no
scikit-learn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.benchmark.figures import load_ground_truth

from .features import doc_rows, load_keywords

CATEGORIES = ("header_footer", "logo", "other", "decorative")
LABELS = (*CATEGORIES, "none")

# The features each category's model uses; CATEGORY_FEATURES is what is dumped and analysed.
MODEL_FEATURES: dict[str, list[str]] = {
    "header_footer": ["repeat_hash_share", "repeat_box_share", "edge_dist", "height", "area", "has_caption"],
    "logo": [
        "page_frac", "repeat_box_share", "repeat_hash_share", "page1_and_keyword", "kw_prepared_for",
        "y_center", "area", "has_caption",
        "pair_l1_early_norepeat", "pair_l2_small_nocap_norepeat", "pair_l4_early_small_nocap",
        "pair_l5_early_norepeat_small", "pair_l8_prepfor_small_norepeat",
    ],
    "other": [
        "edge_dist", "grey_share", "repeat_hash_share", "near_credentials",
        "pair_o1_body_grey", "pair_o5_creds_small", "pair_o6_grey_norepeat", "pair_o7_body_creds",
        "pair_o9_body_grey_small", "pair_o10_grey_signoff",
    ],
    "decorative": [
        "on_page1", "page_frac", "repeat_box_share",
        "pair_d1_page1_big", "pair_d2_page1_wide", "pair_d3_coverback_big", "pair_d4_coverback_wide",
        "pair_d7_big_norepeat_nocap", "pair_d8_early_wide_norepeat", "pair_d11_coverback_wide_norepeat",
    ],
}  # fmt: skip

# Decision thresholds, starting values; tuned once in T4.2.
MIN_CONF = {c: 0.5 for c in CATEGORIES}  # the top category's probability must reach this ...
MARGIN = {c: 0.2 for c in CATEGORIES}  # ... and beat the second highest by this
KEEP_BELOW = 0.5  # top probability under this: keep (confident none); otherwise pass_on

C, MAX_ITER = 1.0, 1000
MODEL_NAME = "filter_v1"


def company(doc: str) -> str:
    """The company id: the doc-name prefix before the first '_' (as in splits.json)."""
    return doc.split("_", 1)[0]


# ---------- features ----------


def doc_features(data_dir: Path, stem: str, keywords: list[str], input_dir: str = "01_raw_docling") -> list[dict]:
    """One feature row per picture, from the stage JSON only (no labels)."""
    doc = json.loads((data_dir / input_dir / f"{stem}.json").read_text())
    return doc_rows(stem, doc, {}, keywords)


def matrix(rows: list[dict], feats: list[str]) -> np.ndarray:
    """Missing columns (a keyword not in the list) count as 0."""
    return np.array([[float(r.get(f, 0)) for f in feats] for r in rows], dtype=float).reshape(len(rows), len(feats))


# ---------- model ----------


@dataclass
class CategoryModel:
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float

    def proba(self, rows: list[dict]) -> np.ndarray:
        x = (matrix(rows, self.features) - np.array(self.mean)) / np.array(self.scale)
        z = x @ np.array(self.coef) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))


def fit_category(rows: list[dict], labels: list[str], category: str) -> CategoryModel:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = MODEL_FEATURES[category]
    x = matrix(rows, feats)
    y = np.array([lab == category for lab in labels], dtype=int)
    scaler = StandardScaler().fit(x)
    if y.min() == y.max():  # no positives (or only positives) to learn from: a constant model
        return CategoryModel(feats, scaler.mean_.tolist(), scaler.scale_.tolist(), [0.0] * len(feats), -50.0 if y.max() == 0 else 50.0)
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER).fit(scaler.transform(x), y)
    return CategoryModel(feats, scaler.mean_.tolist(), scaler.scale_.tolist(), lr.coef_[0].tolist(), float(lr.intercept_[0]))


@dataclass
class Model:
    models: dict[str, CategoryModel]
    keywords: list[str]
    min_conf: dict[str, float]
    margin: dict[str, float]
    keep_below: float
    training_docs: list[str]

    def proba(self, rows: list[dict]) -> dict[str, np.ndarray]:
        return {c: m.proba(rows) for c, m in self.models.items()}

    def to_json(self) -> dict:
        return {
            "name": MODEL_NAME,
            "kind": "one-vs-rest logistic regression per category, after StandardScaler",
            "params": {"C": C, "penalty": "l2", "class_weight": "balanced", "max_iter": MAX_ITER},
            "keywords": self.keywords,
            "thresholds": {"min_conf": self.min_conf, "margin": self.margin, "keep_below": self.keep_below},
            "training_docs": self.training_docs,
            "models": {c: vars(m) for c, m in self.models.items()},
        }

    @classmethod
    def from_json(cls, d: dict) -> Model:
        t = d["thresholds"]
        models = {c: CategoryModel(**m) for c, m in d["models"].items()}
        return cls(models, d["keywords"], t["min_conf"], t["margin"], t["keep_below"], d["training_docs"])

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2))
        return path

    @classmethod
    def load(cls, path: Path) -> Model:
        return cls.from_json(json.loads(path.read_text()))


def labelled(rows: list[dict], truth: dict[str, str]) -> tuple[list[dict], list[str]]:
    """The rows with a review decision, and their labels."""
    keep = [(r, truth[r["ref"]]) for r in rows if truth.get(r["ref"]) in LABELS]
    return [r for r, _ in keep], [lab for _, lab in keep]


def fit(rows_by_doc: dict[str, list[dict]], gt: dict[str, dict[str, str]], keywords: list[str]) -> Model:
    rows, labels = [], []
    for stem, doc_rows_ in rows_by_doc.items():
        r, lab = labelled(doc_rows_, gt.get(stem, {}))
        rows += r
        labels += lab
    models = {c: fit_category(rows, labels, c) for c in CATEGORIES}
    return Model(models, keywords, dict(MIN_CONF), dict(MARGIN), KEEP_BELOW, sorted(rows_by_doc))


def load_features(data_dir: Path, docs: list[str], keywords: list[str], input_dir: str = "01_raw_docling", log=print) -> dict[str, list[dict]]:
    out = {}
    for stem in docs:
        out[stem] = doc_features(data_dir, stem, keywords, input_dir)
        log(f"[features] {stem}: {len(out[stem])} pictures")
    return out


def train(data_dir: Path, docs: list[str], out: Path, log=print) -> Model:
    keywords = load_keywords(data_dir)
    rows_by_doc = load_features(data_dir, docs, keywords, log=log)
    gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    model = fit(rows_by_doc, gt, keywords)
    model.save(out)
    n = sum(len(labelled(r, gt.get(s, {}))[0]) for s, r in rows_by_doc.items())
    log(f"[train] {len(docs)} docs, {n} labelled pictures -> {out}")
    return model


def cv_folds(docs: list[str]) -> list[tuple[list[str], list[str]]]:
    """Leave one company out: (training docs, held-out docs) per company."""
    groups: dict[str, list[str]] = {}
    for d in docs:
        groups.setdefault(company(d), []).append(d)
    return [([d for d in docs if company(d) != c], held) for c, held in sorted(groups.items())]


# ---------- decision ----------


def decide(p: dict[str, float], min_conf: dict[str, float], margin: dict[str, float], keep_below: float) -> tuple[str, str, float]:
    """(rule, top category, top probability); rule is "remove", "keep" or "pass_on"."""
    ranked = sorted(p.items(), key=lambda kv: -kv[1])
    (top, p_top), p_second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
    if p_top >= min_conf[top] and p_top - p_second >= margin[top]:
        return "remove", top, p_top
    if p_top < keep_below:
        return "keep", top, p_top
    return "pass_on", top, p_top
