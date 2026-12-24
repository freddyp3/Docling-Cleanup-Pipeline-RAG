"""Caption correction v2: the comparison on dev, leave-one-company-out -> results/captions_v2/.

Two models on the same features (logistic regression, random forest) against two reference lines (v1's rules, the
nearest caption-like text). Scored in memory with the caption benchmark's own `outcome`.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.benchmark.captions import OUTCOMES, GtCaption, json_files, outcome
from src.filtering.model import cv_groups

from .assign import Options, assign, is_figure_pattern
from .model import BONUS, CUTOFF, best_blocks, decide, fit, folds, load_rows, matrix
from .pairs import FEATURES, TESTED

CUTOFFS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7)
MAX_GAPS = (12, 18, 24, 30, 36, 42, 48, 60, 72, 100)  # v1's distance limit in points
Captions = dict[tuple[str, str], list[str]]  # (doc, picture) -> caption refs


def logistic(rows: list[dict], features: list[str]):
    return fit(rows, features).proba


def forest(rows: list[dict], features: list[str]):
    from sklearn.ensemble import RandomForestClassifier

    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=4)
    rf.fit(matrix(rows, features), [r["label"] for r in rows])
    return lambda rs: rf.predict_proba(matrix(rs, features))[:, 1]


def out_of_fold(rows: dict[str, list[dict]], hashes: dict[str, str], fit_model, features: list[str]) -> dict[str, np.ndarray]:
    """{doc: probability per pair}, each from a model that never saw the doc's company."""
    out = {}
    for train, held in folds(rows, hashes):
        proba = fit_model([r for d in train for r in rows[d]], features)
        out.update({d: proba(rows[d]) if rows[d] else np.zeros(0) for d in held})
    return out


def probability_error(rows: dict[str, list[dict]], probs: dict[str, np.ndarray]) -> float:
    """Average squared distance between the probability and the truth (1 = right block, 0 = wrong one). Lower is better."""
    return round(float(np.mean([(p - r["label"]) ** 2 for d in rows for r, p in zip(rows[d], probs[d])])), 4)


# ---------- probabilities -> captions ----------


def most_likely(rows, probs, cutoff: float = CUTOFF) -> Captions:
    """The first v2 rule: every picture on its own takes its most likely block at or above the cutoff."""
    return {(d, pic): r["refs"].split() for d in rows for pic, (p, r) in best_blocks(rows[d], probs[d]).items() if p >= cutoff}


def page_together(rows, probs, cutoff: float = CUTOFF, bonus: float = BONUS) -> Captions:
    """v2's rule: the best combination on each page."""
    return {(d, pic): r["refs"].split() for d in rows for pic, (_, r) in decide(rows[d], probs[d], cutoff, bonus).items()}


def one_to_one(rows, probs, cutoff: float = CUTOFF) -> Captions:
    """The alternative: each block goes to one picture at most, the combination with the highest total probability."""
    from scipy.optimize import linear_sum_assignment

    out = {}
    for d in rows:
        good = [(r, p) for r, p in zip(rows[d], probs[d]) if p >= cutoff]
        pics, blocks = sorted({r["picture"] for r, _ in good}), sorted({r["refs"] for r, _ in good})
        score = np.zeros((len(pics), len(blocks)))
        for r, p in good:
            score[pics.index(r["picture"]), blocks.index(r["refs"])] = p
        out.update({(d, pics[i]): blocks[j].split() for i, j in zip(*linear_sum_assignment(-score)) if score[i, j] > 0})
    return out


# ---------- scores ----------


def added_texts(rows: dict[str, list[dict]]) -> dict[str, dict[str, str]]:
    """{doc: {ref: text}} of the blocks that come from the PDF"""
    return {d: {r["refs"]: r["added"] for r in rows[d] if r.get("added")} for d in rows}


def outcomes(truth: dict[str, dict[str, GtCaption]], captions: Captions, added: dict[str, dict[str, str]] | None = None) -> dict[tuple[str, str], str]:
    """The benchmark's outcome per scored picture. added: from added_texts(). Every other ref is a block of Docling."""
    out = {}
    for d, pics in truth.items():
        for pic, true in pics.items():
            refs = captions.get((d, pic), [])
            new = (added or {}).get(d, {})
            out[d, pic] = outcome(true, refs, new, {r: "" for r in refs if r not in new})
    return out


def right(o: str) -> bool:
    return o in ("correct", "correct_none")


def per_company(out: dict[tuple[str, str], str], groups: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """{company: (pictures right, pictures)}"""
    res = {}
    for g, docs in groups.items():
        o = [right(x) for (d, _), x in out.items() if d in docs]
        if o:
            res[g] = (sum(o), len(o))
    return res


def summary(name: str, out: dict, v1: dict, groups: dict) -> dict:
    c, mine, old = Counter(out.values()), per_company(out, groups), per_company(v1, groups)
    return {
        "method": name, "right": c["correct"] + c["correct_none"], "accuracy": round((c["correct"] + c["correct_none"]) / len(out), 4),
        **{o: c[o] for o in OUTCOMES},
        "company_average": round(sum(a / n for a, n in mine.values()) / len(mine), 4),
        "companies_better_than_v1": sum(mine[g][0] > old[g][0] for g in mine),
        "companies_worse_than_v1": sum(mine[g][0] < old[g][0] for g in mine),
    }


def cause(true: GtCaption, given: list[str], texts: dict[str, tuple[int, str]], page: int, is_candidate: bool, owner: str | None) -> str:
    """Why a picture is wrong, in words."""
    if true.typed:
        return "Docling never read the caption"
    if not true.refs:
        return "group caption given, ground truth has none"
    if texts[true.refs[0]][0] != page:
        return "caption is on another page"
    if not is_candidate:
        return "true caption is not a candidate"
    if not given:
        return "probability below the cutoff"
    if owner:
        return "took another picture's caption"
    if is_figure_pattern(texts[given[0]][1]) and not is_figure_pattern(texts[true.refs[0]][1]):
        return 'took the "Figure N" line, not the picture\'s own caption'
    return "took another line of the same figure"


def error_list(rows, probs, truth, captions: Captions, texts) -> list[dict]:
    out, added = [], added_texts(rows)
    texts = {d: {**texts[d], **{ref: (0, text) for ref, text in added[d].items()}} for d in rows}
    owners = {(d, r): pic for d, pics in truth.items() for pic, t in pics.items() for r in t.refs}
    for (d, pic), o in outcomes(truth, captions, added).items():
        if right(o):
            continue
        mine = [(r, p) for r, p in zip(rows[d], probs[d]) if r["picture"] == pic]
        true, given = truth[d][pic], captions.get((d, pic), [])
        page = texts[d][pic][0]
        owner = owners.get((d, given[0])) if given else None
        out.append({
            "doc": d, "page": page, "picture": pic, "outcome": o,
            "cause": cause(true, given, texts[d], page, any(r["refs"].split() == true.refs for r, _ in mine), owner),
            "probability": round(max((float(p) for _, p in mine), default=0.0), 3),
            "true_caption": true.typed or " ".join(texts[d][r][1] for r in true.refs),
            "given_caption": " ".join(texts[d][r][1] for r in given),
        })
    return sorted(out, key=lambda e: (e["cause"], e["doc"], e["page"]))


def write_csv(path: Path, rows: list[dict], keep_other_docs: bool = False) -> None:
    """With keep_other_docs, rows of docs not in this run stay (dev and test runs share a file)."""
    cols, old = list(rows[0]) if rows else ["doc"], []
    if keep_other_docs and path.is_file():
        with path.open(newline="") as f:
            old = [r for r in csv.DictReader(f) if r["doc"] not in {r["doc"] for r in rows}]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(old + rows)


def run(data_dir: Path, docs: list[str], out_dir: Path, log=print) -> None:
    rows, truth, hashes = load_rows(data_dir, docs)
    groups = cv_groups(docs, hashes)
    v1: dict[int, Captions] = defaultdict(dict)
    texts: dict[str, dict[str, tuple[int, str]]] = {}  # doc -> ref of a text block or picture -> (page, text)
    files = json_files(data_dir / "01_raw_docling")
    for d in docs:
        doc = json.loads(files[d].read_text())
        texts[d] = {t["self_ref"]: (t["prov"][0]["page_no"] if t.get("prov") else 0, t.get("text", "")) for t in doc["texts"] + doc["pictures"]}
        for g in MAX_GAPS:
            v1[g].update({(d, pic): refs for pic, refs in assign(doc, Options(max_gap=g)).captions.items()})
        del doc
    base, added = outcomes(truth, v1[36]), added_texts(rows)

    def line(name: str, captions: Captions) -> dict:
        return summary(name, outcomes(truth, captions, added), base, groups)

    features, everything = list(FEATURES), [*FEATURES, *TESTED]
    lr, rf = out_of_fold(rows, hashes, logistic, features), out_of_fold(rows, hashes, forest, features)
    nearest = {(d, pic): r["refs"].split() for d in rows for pic, (_, r) in best_blocks(rows[d], [-r["distance"] for r in rows[d]]).items()}
    docling_only, _, _ = load_rows(data_dir, docs, use_pdf=False)
    lr_docling = out_of_fold(docling_only, hashes, logistic, features)
    table = [
        line("v1 rules", v1[36]),
        line("nearest caption-like text", nearest),
        line("logistic regression (5 features)", page_together(rows, lr)),
        summary("logistic regression (5 features), without the PDF", outcomes(truth, page_together(docling_only, lr_docling)), base, groups),
        line("logistic regression (5 features), each picture on its own", most_likely(rows, lr)),
        line("logistic regression (all 12)", page_together(rows, out_of_fold(rows, hashes, logistic, everything))),
        line("random forest (5 features)", page_together(rows, rf)),
        line("random forest (all 12)", page_together(rows, out_of_fold(rows, hashes, forest, everything))),
        line("logistic regression (5 features) one-to-one", one_to_one(rows, lr)),
    ]
    ablation = []
    for name, used in [("the 5 features", features), *((f"without {f}", [x for x in features if x != f]) for f in features),
                       *((f"plus {f}", [*features, f]) for f in TESTED)]:
        probs = out_of_fold(rows, hashes, logistic, used)
        ablation.append({**line(name, page_together(rows, probs)), "probability_error": probability_error(rows, probs)})
    mine, old = per_company(outcomes(truth, page_together(rows, lr), added), groups), per_company(base, groups)
    errors = error_list(rows, lr, truth, page_together(rows, lr), texts)
    write_csv(out_dir / "comparison_dev.csv", table)
    write_csv(out_dir / "features_dev.csv", ablation)
    write_csv(out_dir / "cutoffs_dev.csv", [line(f"{n} {c}", page_together(rows, p, c)) for n, p in (("logistic regression", lr), ("random forest", rf)) for c in CUTOFFS])
    write_csv(out_dir / "v1_max_gap_dev.csv", [line(f"v1 max gap {g} pt", v1[g]) for g in MAX_GAPS])
    write_csv(out_dir / "companies_dev.csv", [{"company": g, "pictures": mine[g][1], "v1_right": old[g][0], "v2_right": mine[g][0]} for g in mine])
    write_csv(out_dir / "errors_dev.csv", errors)
    for r in table + ablation[1:]:
        log(f"{r['method']:<62}{r['right']:>6}{r['accuracy']:>8.4f}  wrong {r['wrong']:>3}  missing {r['missing']:>3}  extra {r['extra']:>2}"
            f"  companies +{r['companies_better_than_v1']} -{r['companies_worse_than_v1']}")
    for c, n in Counter(e["cause"] for e in errors).most_common():
        log(f"  {n:>3}  {c}")
    log(f"[csv] {out_dir}")
