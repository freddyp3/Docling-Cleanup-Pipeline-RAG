"""Table merging v1 model: one logistic regression over pair features.

Variants, all scored on dev with leave-one-company-out cross-validation:
  base     the 13 BASE_FEATURES
  rule     base, then the list-of-tables hard rule overrides the model on the pairs it decides
  lotfeat  BASE_FEATURES + LOT_FEATURES in the model

Decision: p = model probability of merge.
  p >= merge_min               -> merge
  keep_below <= p < merge_min  -> pass_on (not merged, marked; D11)
  p < keep_below               -> separate
The fitted model is saved as JSON (no pickle) and applied with numpy.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.benchmark.tables import BASE_STAGE, GT_FOLDER, NOT_DATA_FILE, json_files, load_not_data, nfc
from src.filtering.model import content_hash, cv_folds

from .features import BASE_FEATURES, DocIndex, doc_rows
from .lot import LOT_FEATURES, ListOfTables, pair_lot

VARIANTS = {"base": BASE_FEATURES, "rule": BASE_FEATURES, "lotfeat": BASE_FEATURES + LOT_FEATURES}

# Decision thresholds: the one place to set them; copied into the model JSON. Frozen after `tune` on dev.
THRESHOLDS = {"merge_min": 0.5, "keep_below": 0.3}
C, MAX_ITER = 1.0, 1000
MODEL_NAME = "merge_v1"


# ---------- rows ----------


def load_rows(data_dir: Path, docs: list[str], log=print) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """{doc: pair rows with base + list-of-tables features and the label (None if undecided / unlabelled)},
    {doc: content hash} (for the cross-validation groups)."""
    base_files = json_files(data_dir / BASE_STAGE)
    gt_files = json_files(data_dir / "03_manual_refined" / GT_FOLDER)
    not_data = load_not_data(data_dir / "03_manual_refined" / NOT_DATA_FILE)
    rows: dict[str, list[dict]] = {}
    hashes: dict[str, str] = {}
    for doc in docs:
        d = json.loads(base_files[doc].read_text())
        hashes[doc] = content_hash(d)
        ix = DocIndex(d)
        lot = ListOfTables.load(data_dir, doc)
        labels = {}
        if doc in gt_files:
            labels = {(p["a"], p["b"]): p.get("merge") for p in json.loads(gt_files[doc].read_text())["pairs"]}
        rs = doc_rows(doc, d, not_data.get(doc, set()), ix)
        for r in rs:
            r.update(pair_lot(ix, lot, r["a"], r["b"], r["page_a"], r["page_b"]))
            lab = labels.get((r["a"], r["b"]))
            r["label"] = lab if isinstance(lab, bool) else None
        rows[doc] = rs
        del d, ix
        gc.collect()
    log(f"[rows] {sum(len(v) for v in rows.values())} candidate pairs in {len(docs)} docs")
    return rows, hashes


def matrix(rows: list[dict], feats: list[str]) -> np.ndarray:
    return np.array([[float(r[f]) for f in feats] for r in rows], dtype=float).reshape(len(rows), len(feats))


# ---------- model ----------


@dataclass
class Model:
    variant: str
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    thresholds: dict = field(default_factory=lambda: dict(THRESHOLDS))
    training_docs: list[str] = field(default_factory=list)

    def z(self, rows: list[dict]) -> np.ndarray:
        """Standardised feature values (n x features)."""
        return (matrix(rows, self.features) - np.array(self.mean)) / np.array(self.scale)

    def proba(self, rows: list[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        return 1.0 / (1.0 + np.exp(-(self.z(rows) @ np.array(self.coef) + self.intercept)))

    def evidence(self, rows: list[dict]) -> list[dict]:
        """Per pair: same-table evidence (sum of the positive contributions), different-table evidence (sum
        of the negative ones, as a positive number) and the top 3 features on each side. A feature's contribution
        is its weight per raw unit x its raw value, so a feature that is 0 (absent) contributes nothing; the
        intercept absorbs the rest: logit(p) = baseline + same - diff (baseline in the model JSON)."""
        out = []
        if not rows:
            return out
        contrib = matrix(rows, self.features) * (np.array(self.coef) / np.array(self.scale))
        for c in contrib:
            pos = sorted(((v, f) for v, f in zip(c, self.features) if v > 0), reverse=True)
            neg = sorted((v, f) for v, f in zip(c, self.features) if v < 0)
            out.append({
                "evidence_same": round(float(sum(v for v, _ in pos)), 3),
                "evidence_diff": round(float(-sum(v for v, _ in neg)), 3),
                "top_same": "; ".join(f"{f} {v:+.2f}" for v, f in pos[:3]),
                "top_diff": "; ".join(f"{f} {v:+.2f}" for v, f in neg[:3]),
            })
        return out

    @property
    def baseline(self) -> float:
        """The logit of a pair with every feature 0."""
        return float(self.intercept - np.sum(np.array(self.coef) * np.array(self.mean) / np.array(self.scale)))

    def raw_weights(self) -> dict[str, float]:
        """Weight per raw unit of each feature (logit change when the feature goes from 0 to 1)."""
        return {f: c / s for f, c, s in zip(self.features, self.coef, self.scale)}

    def to_json(self) -> dict:
        return {"name": MODEL_NAME, **self.__dict__, "baseline": self.baseline, "raw_weights": self.raw_weights()}

    @classmethod
    def from_json(cls, d: dict) -> "Model":
        d = {k: v for k, v in d.items() if k not in ("name", "baseline", "raw_weights")}
        return cls(**d)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> "Model":
        return cls.from_json(json.loads(path.read_text()))


def fit(rows: list[dict], variant: str, training_docs: list[str], thresholds: dict | None = None) -> Model:
    """Fit on the labelled rows (label True / False); unlabelled rows are ignored."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = VARIANTS[variant]
    train = [r for r in rows if isinstance(r.get("label"), bool)]
    x, y = matrix(train, feats), np.array([int(r["label"]) for r in train])
    scaler = StandardScaler().fit(x)
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)  # a constant column (e.g. never fires) stays 0
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER).fit((x - scaler.mean_) / scale, y)
    return Model(variant, list(feats), scaler.mean_.tolist(), scale.tolist(), lr.coef_[0].tolist(),
                 float(lr.intercept_[0]), dict(thresholds or THRESHOLDS), sorted(training_docs))


# ---------- decisions ----------


def decide(p: float, rule: str, variant: str, thresholds: dict) -> tuple[str, str]:
    """(decision, decided_by): decision merge / separate / pass_on; decided_by rule / model / pass_on."""
    if variant == "rule" and rule:
        return rule, "rule"
    if p >= thresholds["merge_min"]:
        return "merge", "model"
    if p >= thresholds["keep_below"]:
        return "pass_on", "pass_on"
    return "separate", "model"


def predict(model: Model, rows: list[dict]) -> list[dict]:
    """The rows with p_merge, decision, decided_by and the evidence breakdown added (copies)."""
    probs = model.proba(rows)
    out = []
    for r, p, ev in zip(rows, probs, model.evidence(rows)):
        dec, by = decide(float(p), r.get("lot_rule", ""), model.variant, model.thresholds)
        out.append({**r, "p_merge": round(float(p), 4), "decision": dec, "decided_by": by, **ev})
    return out


def cross_validate(rows: dict[str, list[dict]], hashes: dict[str, str], variant: str,
                   thresholds: dict | None = None) -> list[dict]:
    """Leave-one-company-out predictions for every doc (companies sharing a report are one group)."""
    docs = sorted(rows)
    out = []
    for train_docs, held in cv_folds(docs, hashes):
        m = fit([r for d in train_docs for r in rows[d]], variant, train_docs, thresholds)
        for d in held:
            out += predict(m, rows[d])
    return out


def chains_from(preds: list[dict]) -> dict[str, list[list[str]]]:
    """{doc: chains of table refs} from the pairs decided merge (consecutive pairs join into one chain)."""
    by_doc: dict[str, list[list[str]]] = {}
    for doc in dict.fromkeys(p["doc"] for p in preds):
        merges = [(p["a"], p["b"]) for p in preds if p["doc"] == doc and p["decision"] == "merge"]
        nxt = dict(merges)
        heads = [a for a, _ in merges if a not in set(nxt.values())]
        chains = []
        for h in heads:
            c = [h]
            while c[-1] in nxt:
                c.append(nxt[c[-1]])
            chains.append(c)
        by_doc[doc] = chains
    return by_doc


def pair_scores(preds: list[dict]) -> dict:
    """Pair-level counts on the labelled pairs (the benchmark's pair metrics, computed in memory)."""
    lab = [p for p in preds if isinstance(p.get("label"), bool)]
    tp = sum(p["decision"] == "merge" and p["label"] for p in lab)
    fp = sum(p["decision"] == "merge" and not p["label"] for p in lab)
    fn = sum(p["decision"] != "merge" and p["label"] for p in lab)
    pr = tp / (tp + fp) if tp + fp else None
    rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"n": len(lab), "tp": tp, "fp": fp, "fn": fn, "precision": pr, "recall": rc, "f1": f1,
            "pass_on": sum(p["decision"] == "pass_on" for p in preds)}


def nfc_docs(docs: list[str]) -> list[str]:
    return [nfc(d) for d in docs]
