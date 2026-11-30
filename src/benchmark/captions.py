"""Caption assignment benchmark.

Scored pictures: ground truth furniture == "none" in 03_manual_refined/annotations/<doc>.json.
Furniture pictures (their captions are dropped by design) and unreviewed pictures are not scored.

Ground-truth caption of a picture:
  annotation "fixed" -> its "captions" refs + "caption_text" (typed caption, if any)
  otherwise          -> the picture's caption refs in 02_post_processed

Predicted caption: the picture's caption refs in the stage JSON, text read from that same JSON.

Matching is by text-block ID (self_ref, e.g. "#/texts/441"): the prediction must start with the
ground-truth refs in the same order. A typed caption has no Docling block, so it matches when the
prediction has, after those refs, only new blocks (refs that are not 02 text blocks) whose texts,
joined with a space and normalized (NFKC, lowercase, whitespace collapsed), equal the typed text.
Without a typed caption the prediction must have nothing more.

Because the comparison is by ID, a stage must keep Docling's text IDs: a ref linked by the stage that
also exists in 02 must carry the same text as in 02, otherwise the run stops.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from src.review_tool import NOT_FURNITURE

from .figures import DEFAULT_STAGES, fmt  # noqa: F401  (DEFAULT_STAGES is used by __main__)

BASE_STAGE = "02_post_processed"
OUTCOMES = ("correct", "wrong", "missing", "extra", "correct_none")


# ---------- helpers ----------


def nfc(name: str) -> str:
    """Doc names with accents are stored decomposed (NFD) in some places and composed (NFC) in others."""
    return unicodedata.normalize("NFC", name)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


def json_files(folder: Path) -> dict[str, Path]:
    """{doc name in NFC: path}"""
    return {nfc(p.stem): p for p in sorted(folder.glob("*.json"))}


def caption_refs(pic: dict) -> list[str]:
    return [c["$ref"] for c in pic.get("captions", [])]


def page_of(pic: dict) -> int | None:
    prov = pic.get("prov") or []
    return prov[0].get("page_no") if prov else None


# ---------- data ----------


@dataclass
class GtCaption:
    refs: list[str]
    typed: str = ""

    @property
    def has_caption(self) -> bool:
        return bool(self.refs) or bool(self.typed)


@dataclass
class GtDoc:
    base: dict  # the 02 DoclingDocument
    captions: dict[str, GtCaption]  # scored pictures only, by picture ref
    n_furniture: int = 0
    n_unreviewed: int = 0

    @property
    def texts(self) -> dict[str, str]:
        return {t["self_ref"]: t["text"] for t in self.base["texts"]}

    @property
    def pictures(self) -> dict[str, dict]:
        return {p["self_ref"]: p for p in self.base["pictures"]}


@dataclass
class PictureResult:
    doc: str
    page: int | None
    picture: str
    gt_refs: list[str]
    gt_typed: str
    gt_text: str
    pred_refs: list[str]
    pred_text: str
    outcome: str


@dataclass
class OutcomeCounts:
    counts: Counter = field(default_factory=Counter)

    def add(self, outcome: str) -> None:
        self.counts[outcome] += 1

    @property
    def n(self) -> int:
        return sum(self.counts.values())

    @property
    def accuracy(self) -> float | None:
        return (self.counts["correct"] + self.counts["correct_none"]) / self.n if self.n else None

    def row(self) -> list:
        return [self.n, *(self.counts[o] for o in OUTCOMES), self.accuracy]


@dataclass
class StageResult:
    stage: str
    overall: OutcomeCounts = field(default_factory=OutcomeCounts)
    by_doc: dict[str, OutcomeCounts] = field(default_factory=lambda: defaultdict(OutcomeCounts))
    pictures: list[PictureResult] = field(default_factory=list)


# ---------- loading ----------


def load_splits(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text())
    dev, test = [nfc(d) for d in data["dev"]], [nfc(d) for d in data["test"]]
    return {"dev": dev, "test": test, "all": sorted(dev + test)}


def load_ground_truth(ann_dir: Path, base_dir: Path, docs: list[str]) -> dict[str, GtDoc]:
    """{doc: GtDoc} for docs of the split with at least one scored picture. Doc names are NFC."""
    ann_files, base_files = json_files(ann_dir), json_files(base_dir)
    gt: dict[str, GtDoc] = {}
    for doc in sorted(nfc(d) for d in docs):
        if doc not in ann_files:
            continue
        if doc not in base_files:
            raise SystemExit(f"{doc}: annotations exist but {base_dir.name}/{doc}.json is missing")
        decisions = json.loads(ann_files[doc].read_text())["pictures"]
        base = json.loads(base_files[doc].read_text())
        g = GtDoc(base, {})
        for pic in base["pictures"]:
            e = decisions.get(pic["self_ref"], {})
            furn = e.get("furniture")
            if not furn:
                g.n_unreviewed += 1
            elif furn != NOT_FURNITURE:
                g.n_furniture += 1
            elif e.get("fixed"):
                g.captions[pic["self_ref"]] = GtCaption(list(e.get("captions", [])), e.get("caption_text") or "")
            else:
                g.captions[pic["self_ref"]] = GtCaption(caption_refs(pic))
        unknown = set(decisions) - set(g.pictures)
        if unknown:
            raise SystemExit(f"{doc}: annotated pictures not in {base_dir.name}: {sorted(unknown)[:5]}")
        if g.captions:
            gt[doc] = g
    return gt


# ---------- scoring ----------


def match(gt: GtCaption, pred_refs: list[str], pred_texts: dict[str, str], base_texts: dict[str, str]) -> bool:
    k = len(gt.refs)
    if pred_refs[:k] != gt.refs:
        return False
    rest = pred_refs[k:]
    if not gt.typed:
        return not rest
    if not rest or any(r in base_texts for r in rest):  # typed text only matches new blocks
        return False
    return norm_text(" ".join(pred_texts[r] for r in rest)) == norm_text(gt.typed)


def outcome(gt: GtCaption, pred_refs: list[str], pred_texts: dict[str, str], base_texts: dict[str, str]) -> str:
    if not gt.has_caption:
        return "extra" if pred_refs else "correct_none"
    if not pred_refs:
        return "missing"
    return "correct" if match(gt, pred_refs, pred_texts, base_texts) else "wrong"


def check_text_ids(stage: str, doc: str, stage_doc: dict, base_texts: dict[str, str]) -> dict[str, str]:
    """Texts of the stage by ref. Stops if a linked caption ref exists in 02 with a different text:
    the stage renumbered the text blocks, so comparing IDs would be meaningless."""
    texts = {t["self_ref"]: t.get("text", "") for t in stage_doc.get("texts", [])}
    for pic in stage_doc.get("pictures", []):
        for r in caption_refs(pic):
            if r not in texts:
                raise SystemExit(f"{stage}/{doc}: {pic['self_ref']} links caption {r}, which is not a text in the file")
            if r in base_texts and texts[r] != base_texts[r]:
                raise SystemExit(
                    f"{stage}/{doc}: caption {r} of {pic['self_ref']} has a different text than in {BASE_STAGE} "
                    f"({texts[r][:60]!r} vs {base_texts[r][:60]!r}). Keep Docling's text IDs and append new blocks."
                )
    return texts


def score_stage(stage: str, stage_dir: Path, gt: dict[str, GtDoc]) -> StageResult:
    res = StageResult(stage)
    stage_files = json_files(stage_dir)
    for doc, g in gt.items():
        if doc not in stage_files:
            raise SystemExit(f"missing prediction file: {stage_dir / doc}.json")
        stage_doc = json.loads(stage_files[doc].read_text())
        base_texts = g.texts
        texts = check_text_ids(stage, doc, stage_doc, base_texts)
        preds = {p["self_ref"]: caption_refs(p) for p in stage_doc.get("pictures", [])}
        base_pics = g.pictures
        for ref in sorted(g.captions, key=lambda r: int(r.rsplit("/", 1)[1])):
            if ref not in preds:
                raise SystemExit(f"{stage}/{doc}: ground-truth picture {ref} not in prediction")
            truth, pred = g.captions[ref], preds[ref]
            o = outcome(truth, pred, texts, base_texts)
            res.overall.add(o)
            res.by_doc[doc].add(o)
            res.pictures.append(
                PictureResult(
                    doc=doc,
                    page=page_of(base_pics[ref]),
                    picture=ref,
                    gt_refs=truth.refs,
                    gt_typed=truth.typed,
                    gt_text=" | ".join([base_texts.get(r, r) for r in truth.refs] + ([truth.typed] if truth.typed else [])),
                    pred_refs=pred,
                    pred_text=" | ".join(texts[r] for r in pred),
                    outcome=o,
                )
            )
    return res


# ---------- output ----------


def print_report(split: str, docs: list[str], gt: dict[str, GtDoc], results: list[StageResult], log=print) -> None:
    caps = [c for g in gt.values() for c in g.captions.values()]
    n_cap = sum(c.has_caption for c in caps)
    n_typed = sum(bool(c.typed) for c in caps)
    n_furn = sum(g.n_furniture for g in gt.values())
    n_unrev = sum(g.n_unreviewed for g in gt.values())
    log(f"Split: {split} ({len(docs)} docs, {len(gt)} with ground truth, {len(caps)} scored pictures)")
    log(
        f"Ground truth: {n_cap} with a caption ({n_typed} with a typed part), {len(caps) - n_cap} without"
        f"  (not scored: {n_furn} furniture, {n_unrev} unreviewed)"
    )
    log("")
    widths = {o: len(o) + 2 for o in OUTCOMES}
    header = f"{'stage':<22}{'n':>6}" + "".join(f"{o:>{widths[o]}}" for o in OUTCOMES) + f"{'Acc':>8}"
    log(header)
    log("-" * len(header))
    for r in results:
        c = r.overall
        log(f"{r.stage:<22}{c.n:>6}" + "".join(f"{c.counts[o]:>{widths[o]}}" for o in OUTCOMES) + f"{fmt(c.accuracy):>8}")
    log("")
    log("Accuracy = (correct + correct_none) / n. Per doc and per picture: see the CSVs.")


def write_csvs(out_dir: Path, split: str, results: list[StageResult]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["n", *OUTCOMES, "accuracy"]

    summary = out_dir / f"captions_{split}_summary.csv"
    with summary.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", *cols])
        for r in results:
            w.writerow([r.stage, *r.overall.row()])

    by_doc = out_dir / f"captions_{split}_by_doc.csv"
    with by_doc.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "doc", *cols])
        for r in results:
            for doc, c in sorted(r.by_doc.items()):
                w.writerow([r.stage, doc, *c.row()])

    by_pic = out_dir / f"captions_{split}_by_picture.csv"
    with by_pic.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "doc", "page", "picture", "gt_refs", "gt_text", "pred_refs", "pred_text", "outcome"])
        for r in results:
            for p in r.pictures:
                gt_refs = " ".join(p.gt_refs + (["typed"] if p.gt_typed else []))
                w.writerow([r.stage, p.doc, p.page, p.picture, gt_refs, p.gt_text, " ".join(p.pred_refs), p.pred_text, p.outcome])

    return [summary, by_doc, by_pic]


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
    gt = load_ground_truth(gt_dir or data_dir / "03_manual_refined" / "annotations", data_dir / BASE_STAGE, docs)
    if not gt:
        raise SystemExit(f"no reviewed figures (furniture 'none') for split '{split}' yet; review some docs first")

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
