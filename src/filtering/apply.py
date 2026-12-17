"""Apply figure filtering v1 to DoclingDocument JSONs (T2.1, T3.3) and list its errors.

Output: a copy of each input JSON. Only the pictures the model removes change:
content_layer -> "furniture", captions -> [] (the caption text items stay in body), and a
classification annotation (provenance "filter_v1:<category>"). A pass_on picture stays in body
with a classification annotation whose class is "pass_on". Next to the JSONs,
filter_v1_predictions.csv has every picture's probabilities and rule.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from src.benchmark.figures import load_ground_truth, load_predictions
from src.review_tool import FURNITURE_CATEGORIES

from .features import load_keywords
from .model import CATEGORIES, MODEL_NAME, Model, content_hashes, cv_folds, decide, fit, load_features

PREDICTIONS_CSV = f"{MODEL_NAME}_predictions.csv"
PROBABILITIES = ["p_top", *[f"p_{c}" for c in CATEGORIES]]


def predict(model: Model, rows: list[dict]) -> list[dict]:
    """One decision per picture of a document (rows: its features): ref, page, rule (remove, keep or pass_on), the top
    category, its probability p_top and every category's (p_<category>)."""
    probs = model.proba(rows)
    out = []
    for i, r in enumerate(rows):
        p = {c: float(probs[c][i]) for c in CATEGORIES}
        rule, top, p_top = decide(p, model.min_conf, model.margin, model.keep_below)
        pred = {"ref": r["ref"], "page": r["page"], "rule": rule, "top": top, "p_top": p_top}
        out.append({**pred, **{f"p_{c}": p[c] for c in CATEGORIES}})
    return out


def annotate(doc: dict, preds: list[dict]) -> dict:
    """Copy of doc with the decisions from predict() applied."""
    out = json.loads(json.dumps(doc))
    decisions = {p["ref"]: (p["rule"], p["top"], p["p_top"]) for p in preds}
    for pic in out["pictures"]:
        rule, top, p = decisions.get(pic["self_ref"], ("keep", "", 0.0))
        if rule == "remove":
            pic["content_layer"] = "furniture"
            pic["captions"] = []
            cls = top
        elif rule == "pass_on":
            cls = "pass_on"
        else:
            continue
        pic.setdefault("annotations", []).append(
            {"kind": "classification", "provenance": f"{MODEL_NAME}:{cls}", "predicted_classes": [{"class_name": cls, "confidence": round(p, 4)}]}
        )
    return out


def apply_docs(
    model_for: dict[str, Model],
    rows_by_doc: dict[str, list[dict]],
    data_dir: Path,
    input_dir: str,
    out_dir: Path,
    log=print,
) -> Counter:
    """model_for: the model that scores each doc (the full model, or its cross-validation fold's)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    pred_csv = out_dir / PREDICTIONS_CSV
    # Keep other docs' rows (e.g. test docs from the final model next to dev docs from cross-validation).
    kept = []
    if pred_csv.exists():
        with pred_csv.open() as f:
            kept = [r for r in csv.reader(f)][1:]
        kept = [r for r in kept if r and r[0] not in rows_by_doc]
    with pred_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc", "ref", "page", "rule", "top", *PROBABILITIES])
        w.writerows(kept)
        for stem, rows in rows_by_doc.items():
            preds = predict(model_for[stem], rows)
            for p in preds:
                counts[p["top"] if p["rule"] == "remove" else p["rule"]] += 1
                w.writerow([stem, p["ref"], p["page"], p["rule"], p["top"], *[round(p[k], 4) for k in PROBABILITIES]])
            doc = json.loads((data_dir / input_dir / f"{stem}.json").read_text())
            (out_dir / f"{stem}.json").write_text(json.dumps(annotate(doc, preds), indent=2))
            log(f"[figures] {stem}")
    return counts


def figures(
    data_dir: Path,
    split: str,
    docs: list[str],
    input_dir: str,
    out_dir: Path,
    model_path: Path,
    cv: str | None = None,
    log=print,
) -> Counter:
    if split == "all":
        raise SystemExit("--split all is refused: run dev (--cv company) and test (final model) separately")
    if cv and split != "dev":
        raise SystemExit("--cv is for the dev split only (the test split is never trained on)")
    if not cv and split == "dev":
        raise SystemExit("--split dev needs --cv company: dev is only scored out-of-fold (the final model is trained on dev)")
    if cv:
        keywords = load_keywords(data_dir)
        rows_by_doc = load_features(data_dir, docs, keywords, input_dir, log=log)
        gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
        folds = cv_folds(docs, content_hashes(data_dir, docs, input_dir))
        model_for = {}
        for train_docs, held in folds:
            m = fit({d: rows_by_doc[d] for d in train_docs}, gt, keywords)
            model_for.update({d: m for d in held})
        log(f"[figures] leave-one-company-out: {len(folds)} folds (companies with identical documents merged)")
    else:
        model = Model.load(model_path)
        rows_by_doc = load_features(data_dir, docs, model.keywords, input_dir, log=log)
        model_for = {d: model for d in docs}
    counts = apply_docs(model_for, rows_by_doc, data_dir, input_dir, out_dir, log)
    removed = sum(counts[c] for c in CATEGORIES)
    log(
        f"[figures] {out_dir}: {sum(counts.values())} pictures; removed {removed} ("
        + ", ".join(f"{c} {counts[c]}" for c in CATEGORIES)
        + f"), pass_on {counts['pass_on']}, keep {counts['keep']}"
    )
    return counts


# ---------- errors ----------

ERROR_COLUMNS = ["error", "doc", "page", "ref", "truth", "removed", "predicted_category", "rule", "p_top", *[f"p_{c}" for c in CATEGORIES]]


def _rule(pic: dict, removed: bool) -> str:
    for a in pic.get("annotations", []):
        prov = a.get("provenance", "")
        if a.get("kind") == "classification" and prov.startswith(f"{MODEL_NAME}:"):
            return "pass_on" if prov == f"{MODEL_NAME}:pass_on" else prov
    return "removed" if removed else "keep"


def errors(data_dir: Path, stage_dir: Path, docs: list[str], out: Path, log=print) -> list[dict]:
    """Every FP (kept picture removed), FN (furniture kept) and wrong_category (removed as the wrong category)."""
    gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    probs: dict[tuple[str, str], dict] = {}
    pred_csv = stage_dir / PREDICTIONS_CSV
    if pred_csv.exists():
        with pred_csv.open() as f:
            probs = {(r["doc"], r["ref"]): r for r in csv.DictReader(f)}
    rows = []
    for stem, truth in gt.items():
        preds = load_predictions(stage_dir, stem)
        pics = {p["self_ref"]: p for p in json.loads((stage_dir / f"{stem}.json").read_text())["pictures"]}
        for ref, label in truth.items():
            if ref not in preds:
                raise SystemExit(f"{stage_dir.name}/{stem}: ground-truth picture {ref} not in prediction")
            removed, cat = preds[ref]
            should = label in FURNITURE_CATEGORIES
            if removed and not should:
                kind = "FP"
            elif should and not removed:
                kind = "FN"
            elif removed and cat in FURNITURE_CATEGORIES and cat != label:
                kind = "wrong_category"
            else:
                continue
            pic = pics[ref]
            p = probs.get((stem, ref), {})
            rows.append({
                "error": kind,
                "doc": stem,
                "page": pic["prov"][0]["page_no"] if pic.get("prov") else "",
                "ref": ref,
                "truth": label,
                "removed": int(removed),
                "predicted_category": cat or "",
                "rule": _rule(pic, removed),
                "p_top": p.get("p_top", ""),
                **{f"p_{c}": p.get(f"p_{c}", "") for c in CATEGORIES},
            })  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ERROR_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    c = Counter(r["error"] for r in rows)
    log(f"[errors] {out}: " + ", ".join(f"{k} {c[k]}" for k in ("FP", "FN", "wrong_category")))
    return rows
