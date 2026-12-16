"""Table merging benchmark.

Docling's layout model works per page, so a table that runs over a page break comes out as
separate TableItems, one per page. A merge pair is two of those pieces that belong together:
piece A ends on page p and piece B, the next table in reading order, starts on page p + 1.

Ground truth: 03_manual_refined/tables/<doc>.json lists every candidate pair of the doc
(consecutive body tables in reading order on consecutive pages, from `candidate_pairs`) with
"merge": true or false. Table refs are 02_post_processed refs. Docs without a file are not scored.

Only data tables count. 03_manual_refined/tables_not_data.json lists the tables that are not
(tables of contents, lists of figures / tables, glossaries and unit lists, page headers detected as
tables): candidate_pairs skips them, so the data tables on either side of one can still pair, and
any labelled pair that touches one is dropped from the ground truth. A predicted merge that touches
one is ignored (neither TP nor FP).

Prediction: a merged table is one TableItem with one prov per piece (Docling's convention for an
item that spans pages). Each prov is matched to the 02 table on the same page with the highest
bbox IoU (at least MIN_IOU), and consecutive provs give the predicted pairs. A table with a single
prov predicts nothing, so 01_raw_docling and 02_post_processed predict no merges.

Metrics:
  pairs   TP / FP / FN, precision, recall, F1 on merge pairs. TN = separate pairs ("merge": false) left alone.
          False positive rate (fpr): of all separate pairs, the share that was wrongly merged = FP / (FP + TN).
          Merging two tables that are not a candidate pair is an FP too.
  chains  a chain is one logical table, i.e. the pieces joined by ground-truth merge pairs
          (2 or more pieces). A chain is exact if one predicted table covers exactly its pieces.
          chain accuracy = exact chains / chains.

--decided-only scores only the pairs that have a decision (true / false). Undecided pairs (null, or on
hold) count neither way: a prediction on one is ignored, and chains that touch an undecided pair's
tables are left out (they might be longer or shorter than the decided pairs show). Without it, the run
stops if any pair of a scored doc is undecided.
"""

from __future__ import annotations

import csv
import gc
import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .figures import fmt

DEFAULT_STAGES = ("01_raw_docling", "02_post_processed")
BASE_STAGE = "02_post_processed"
GT_FOLDER = "tables"
NOT_DATA_FILE = "tables_not_data.json"
MIN_IOU = 0.5

COUNT_COLS = ["tp", "fp", "fn", "tn", "chains", "chains_exact"]
METRIC_COLS = ["precision", "recall", "f1", "fpr", "chain_accuracy"]

Pair = tuple[str, str]


# ---------- helpers ----------


def nfc(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def json_files(folder: Path) -> dict[str, Path]:
    """{doc name in NFC: path}"""
    return {nfc(p.stem): p for p in sorted(folder.glob("*.json"))}


def load_splits(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text())
    dev, test = [nfc(d) for d in data["dev"]], [nfc(d) for d in data["test"]]
    return {"dev": dev, "test": test, "all": sorted(dev + test)}


def box(bbox: dict, page_height: float) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) with the origin at the top left."""
    if bbox.get("coord_origin", "BOTTOMLEFT") == "BOTTOMLEFT":
        return bbox["l"], page_height - bbox["t"], bbox["r"], page_height - bbox["b"]
    return bbox["l"], bbox["t"], bbox["r"], bbox["b"]


def iou(a: tuple, b: tuple) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])
    return inter / (area(a) + area(b) - inter)


def page_height(doc: dict, page_no: int) -> float:
    return doc["pages"][str(page_no)]["size"]["height"]


def reading_order(doc: dict) -> list[dict]:
    """Body items with a prov, depth first through the body tree (Docling's reading order)."""
    index = {}
    for key in ("texts", "tables", "pictures", "groups", "key_value_items", "form_items"):
        for it in doc.get(key, []):
            index[it["self_ref"]] = it
    out: list[dict] = []
    stack = [c["$ref"] for c in reversed(doc.get("body", {}).get("children", []))]
    while stack:
        it = index.get(stack.pop())
        if it is None:
            continue
        if it.get("prov") and it.get("content_layer", "body") == "body":
            out.append(it)
        stack.extend(c["$ref"] for c in reversed(it.get("children", [])))
    return out


def load_not_data(path: Path) -> dict[str, set[str]]:
    """{doc name in NFC: refs of its tables that are not data tables}; {} if the file is missing."""
    if not path.is_file():
        return {}
    return {nfc(doc): set(refs) for doc, refs in json.loads(path.read_text())["docs"].items()}


def candidate_pairs(doc: dict, skip: set[str] = frozenset()) -> list[dict]:
    """Consecutive body tables in reading order where the second starts on the page after the first ends.
    Tables in `skip` (not data tables) are left out, as if they were not there."""
    tables = [it for it in reading_order(doc)
              if it.get("label") in ("table", "document_index") and it["self_ref"] not in skip]
    out = []
    for a, b in zip(tables, tables[1:]):
        pa, pb = a["prov"][-1]["page_no"], b["prov"][0]["page_no"]
        if pb == pa + 1:
            out.append({"a": a["self_ref"], "b": b["self_ref"], "page_a": pa, "page_b": pb})
    return out


# ---------- data ----------


@dataclass
class GtDoc:
    pairs: set[Pair]  # ground-truth merge pairs
    n_candidates: int
    tables: dict[str, list[tuple[int, tuple]]]  # 02 table ref -> [(page, box)]
    undecided: set[Pair] = field(default_factory=set)  # only with decided_only
    not_data: set[str] = field(default_factory=set)  # refs of tables that are not data tables
    separate: set[Pair] = field(default_factory=set)  # pairs decided as not a merge

    @property
    def chains(self) -> list[frozenset[str]]:
        open_tables = {t for pair in self.undecided for t in pair}
        return [c for c in chains(self.pairs) if not c & open_tables]


def chains(pairs: set[Pair]) -> list[frozenset[str]]:
    """Connected groups of pieces joined by the pairs."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[str, set[str]] = defaultdict(set)
    for x in list(parent):
        groups[find(x)].add(x)
    return sorted((frozenset(g) for g in groups.values()), key=lambda g: sorted(g))


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    chains: int = 0
    chains_exact: int = 0

    def add(self, other: "Counts") -> None:
        for k in COUNT_COLS:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def metrics(self) -> dict[str, float | None]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        f1_den = 2 * self.tp + self.fp + self.fn
        return {
            "precision": p,
            "recall": r,
            "f1": 2 * self.tp / f1_den if f1_den else None,
            "fpr": self.fp / (self.fp + self.tn) if self.fp + self.tn else None,
            "chain_accuracy": self.chains_exact / self.chains if self.chains else None,
        }


@dataclass
class StageResult:
    stage: str
    overall: Counts = field(default_factory=Counts)
    by_doc: dict[str, Counts] = field(default_factory=dict)
    pairs: list[tuple[str, str, str, str]] = field(default_factory=list)  # (doc, a, b, outcome)


# ---------- loading ----------


def table_boxes(doc: dict) -> dict[str, list[tuple[int, tuple]]]:
    return {
        t["self_ref"]: [(p["page_no"], box(p["bbox"], page_height(doc, p["page_no"]))) for p in t.get("prov", [])]
        for t in doc["tables"]
    }


def load_ground_truth(gt_dir: Path, base_dir: Path, docs: list[str], decided_only: bool = False,
                      not_data: dict[str, set[str]] | None = None) -> dict[str, GtDoc]:
    gt_files, base_files = json_files(gt_dir) if gt_dir.is_dir() else {}, json_files(base_dir)
    not_data = not_data or {}
    gt: dict[str, GtDoc] = {}
    for doc in sorted(nfc(d) for d in docs):
        if doc not in gt_files:
            continue
        if doc not in base_files:
            raise SystemExit(f"{doc}: table labels exist but {base_dir.name}/{doc}.json is missing")
        skip = not_data.get(doc, set())
        labels = [p for p in json.loads(gt_files[doc].read_text())["pairs"] if p["a"] not in skip and p["b"] not in skip]
        undecided = [p for p in labels if not isinstance(p.get("merge"), bool)]
        if undecided and not decided_only:
            raise SystemExit(f"{doc}: {len(undecided)} candidate pairs have no merge decision (use --decided-only to skip them)")
        base = json.loads(base_files[doc].read_text())
        boxes = table_boxes(base)
        del base
        gc.collect()
        for p in labels:
            for ref in (p["a"], p["b"]):
                if ref not in boxes:
                    raise SystemExit(f"{doc}: labelled table {ref} not in {base_dir.name}")
        gt[doc] = GtDoc(
            pairs={(p["a"], p["b"]) for p in labels if p.get("merge") is True},
            n_candidates=len(labels) - len(undecided),
            tables=boxes,
            undecided={(p["a"], p["b"]) for p in undecided},
            not_data=skip,
            separate={(p["a"], p["b"]) for p in labels if p.get("merge") is False},
        )
    return gt


def match_prov(page: int, b: tuple, base: dict[str, list[tuple[int, tuple]]]) -> str | None:
    best, best_iou = None, MIN_IOU
    for ref, provs in base.items():
        for pg, bb in provs:
            if pg == page:
                v = iou(b, bb)
                if v >= best_iou:
                    best, best_iou = ref, v
    return best


def predicted_groups(stage_doc: dict, base: dict[str, list[tuple[int, tuple]]], where: str) -> list[list[str]]:
    """For each multi-prov table of the stage: its pieces as 02 table refs, in prov order."""
    groups = []
    for t in stage_doc["tables"]:
        provs = t.get("prov", [])
        if len(provs) < 2:
            continue
        refs = []
        for p in provs:
            ref = match_prov(p["page_no"], box(p["bbox"], page_height(stage_doc, p["page_no"])), base)
            if ref is None:
                raise SystemExit(f"{where}: {t['self_ref']} prov on page {p['page_no']} matches no {BASE_STAGE} table")
            if not refs or refs[-1] != ref:
                refs.append(ref)
        if len(refs) > 1:
            groups.append(refs)
    return groups


# ---------- scoring ----------


def score_doc(truth: GtDoc, groups: list[list[str]]) -> tuple[Counts, list[tuple[str, str, str]]]:
    pred = {(a, b) for g in groups for a, b in zip(g, g[1:]) if a not in truth.not_data and b not in truth.not_data}
    pred -= truth.undecided
    c = Counts(tp=len(pred & truth.pairs), fp=len(pred - truth.pairs), fn=len(truth.pairs - pred),
               tn=len(truth.separate - pred))
    gold_chains = truth.chains
    pred_sets = {frozenset(g) for g in groups}
    c.chains = len(gold_chains)
    c.chains_exact = sum(ch in pred_sets for ch in gold_chains)
    rows = [(a, b, "tp" if (a, b) in pred else "fn") for a, b in sorted(truth.pairs)]
    rows += [(a, b, "fp") for a, b in sorted(pred - truth.pairs)]
    return c, rows


def score_stage(stage: str, stage_dir: Path, gt: dict[str, GtDoc]) -> StageResult:
    res = StageResult(stage)
    files = json_files(stage_dir)
    for doc, truth in gt.items():
        if doc not in files:
            raise SystemExit(f"missing prediction file: {stage_dir / doc}.json")
        stage_doc = json.loads(files[doc].read_text())
        groups = predicted_groups(stage_doc, truth.tables, f"{stage}/{doc}")
        del stage_doc
        gc.collect()
        c, rows = score_doc(truth, groups)
        res.by_doc[doc] = c
        res.overall.add(c)
        res.pairs += [(doc, *r) for r in rows]
    return res


# ---------- output ----------


def print_report(split: str, docs: list[str], gt: dict[str, GtDoc], results: list[StageResult], log=print) -> None:
    n_cand = sum(g.n_candidates for g in gt.values())
    n_pos = sum(len(g.pairs) for g in gt.values())
    n_chains = sum(len(g.chains) for g in gt.values())
    n_open = sum(len(g.undecided) for g in gt.values())
    log(f"Split: {split} ({len(docs)} docs, {len(gt)} with table labels)")
    log(f"Ground truth: {n_cand} decided candidate pairs, {n_pos} merge pairs, {n_chains} chains (tables over 2+ pages)")
    if n_open:
        log(f"Not scored: {n_open} undecided pairs (--decided-only)")
    log("")
    header = (
        f"{'stage':<22}{'TP':>6}{'FP':>6}{'FN':>6}{'TN':>6}  "
        f"{'P':>6} {'R':>6} {'F1':>6} {'FPR':>6}  {'chains':>6} {'exact':>6} {'ChAcc':>6}"
    )
    log(header)
    log("-" * len(header))
    for r in results:
        c, m = r.overall, r.overall.metrics()
        log(
            f"{r.stage:<22}{c.tp:>6}{c.fp:>6}{c.fn:>6}{c.tn:>6}  "
            f"{fmt(m['precision']):>6} {fmt(m['recall']):>6} {fmt(m['f1']):>6} {fmt(m['fpr']):>6}  "
            f"{c.chains:>6} {c.chains_exact:>6} {fmt(m['chain_accuracy']):>6}"
        )


def write_csvs(out_dir: Path, split: str, results: list[StageResult]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / f"tables_{split}_summary.csv"
    with summary.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", *COUNT_COLS, *METRIC_COLS])
        for r in results:
            m = r.overall.metrics()
            w.writerow([r.stage, *(getattr(r.overall, k) for k in COUNT_COLS), *(m[k] for k in METRIC_COLS)])

    by_doc = out_dir / f"tables_{split}_by_doc.csv"
    with by_doc.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "doc", *COUNT_COLS, *METRIC_COLS])
        for r in results:
            for doc, c in sorted(r.by_doc.items()):
                m = c.metrics()
                w.writerow([r.stage, doc, *(getattr(c, k) for k in COUNT_COLS), *(m[k] for k in METRIC_COLS)])

    by_pair = out_dir / f"tables_{split}_by_pair.csv"
    with by_pair.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "doc", "a", "b", "outcome"])
        for r in results:
            w.writerows([r.stage, *row] for row in r.pairs)
    return [summary, by_doc, by_pair]


def run(
    data_dir: Path,
    splits_path: Path,
    split: str,
    stages: list[str],
    out_dir: Path,
    gt_dir: Path | None = None,
    log=print,
    decided_only: bool = False,
) -> list[StageResult]:
    docs = load_splits(splits_path)[split]
    not_data = load_not_data(data_dir / "03_manual_refined" / NOT_DATA_FILE)
    gt = load_ground_truth(gt_dir or data_dir / "03_manual_refined" / GT_FOLDER, data_dir / BASE_STAGE, docs, decided_only,
                           not_data)
    if not gt:
        raise SystemExit(f"no table labels for split '{split}' yet")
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
