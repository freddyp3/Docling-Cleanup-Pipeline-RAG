"""Caption correction v2, step 2: the model and the decision.

Logistic regression gives every (picture, block) pair a probability. Then decide() picks the captions of a page together: a
picture takes a likely block or none, a block can be the caption of several pictures (a row of photos), and a "Figure N" caption
that nobody uses counts against the choice.
The fitted model is saved as JSON and applied with numpy, like the other two methods.
"""

from __future__ import annotations

import json
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from src.benchmark.captions import BASE_STAGE, GtCaption, json_files, load_ground_truth, nfc, norm_text
from src.filtering.model import content_hash, cv_folds

from .assign import apply_captions
from .pairs import FEATURES, doc_rows, pictures_in_play
from .pdf_text import PdfCaptions, drop_unused, find_captions, read_pages

CUTOFF = 0.2  # middle of the flat region on dev (0.05 to 0.3)
UNSURE = 0.5  # a caption below this probability is still given, but the picture is marked pass_on
BONUS = 3.0  # for using a "Figure N" caption, on the scale of the model's score. Flat on dev from 2 to 4.
C, MAX_ITER = 1.0, 1000
MODEL_NAME = "caption_v2"


def matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    return np.array([[float(r[f]) for f in features] for r in rows], dtype=float).reshape(len(rows), len(features))


@dataclass
class Model:
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    cutoff: float = CUTOFF
    unsure: float = UNSURE
    bonus: float = BONUS
    training_docs: list[str] = field(default_factory=list)

    def proba(self, rows: list[dict]) -> np.ndarray:
        """Probability that the block is the picture's caption, per pair."""
        z = (matrix(rows, self.features) - np.array(self.mean)) / np.array(self.scale)
        return 1.0 / (1.0 + np.exp(-(z @ np.array(self.coef) + self.intercept)))

    def weights(self) -> dict[str, float]:
        """How much each feature adds to the score when it goes up by 1."""
        return {f: c / s for f, c, s in zip(self.features, self.coef, self.scale)}

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": MODEL_NAME, **self.__dict__, "weights": self.weights()}, indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> Model:
        return cls(**{k: v for k, v in json.loads(path.read_text()).items() if k not in ("name", "weights")})


def fit(rows: list[dict], features: list[str] | None = None, training_docs: list[str] | None = None) -> Model:
    """No class weights, so a probability can be read as it is: about 9 of 10 pairs at 0.9 are right."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    features = list(features or FEATURES)
    rows = [r for r in rows if not r.get("unclear")] or rows
    x, y = matrix(rows, features), np.array([r["label"] for r in rows])
    scaler = StandardScaler().fit(x)
    if y.min() == y.max():  # only right or only wrong pairs to learn from (tiny data): the same answer for every pair
        return Model(features, scaler.mean_.tolist(), scaler.scale_.tolist(), [0.0] * len(features), 50.0 if y[0] else -50.0)
    lr = LogisticRegression(C=C, max_iter=MAX_ITER).fit(scaler.transform(x), y)
    return Model(features, scaler.mean_.tolist(), scaler.scale_.tolist(), lr.coef_[0].tolist(), float(lr.intercept_[0]),
                 training_docs=sorted(training_docs or []))


# ---------- training data ----------


def holds_part(block: str, typed: str) -> bool:
    """Docling read a part of this typed caption, or merged it with another one: at least 80 % of the shorter text is one piece of
    the longer one. Such a block is neither a right nor a wrong example, so the model doesn't learn from it."""
    a, b = ("".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum()) for s in (block, typed))
    shorter = min(len(a), len(b))
    return shorter > 0 and SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size >= 0.8 * shorter


def pdf_files(data_dir: Path) -> dict[str, Path]:
    """{doc: its PDF}, for the docs that have one"""
    return {nfc(p.stem): p for p in sorted((data_dir / "00_source_pdfs").glob("*.pdf"))}


def load_rows(data_dir: Path, docs: list[str], stage: str = "01_raw_docling", use_pdf: bool = True):
    """Dev only: {doc: pair rows with a label}, {doc: {picture: true caption}}, {doc: content hash}.
    label = 1 if the block is the picture's caption in the ground truth (03_manual_refined). unclear = 1: see holds_part().
    added = the text of a block that comes from the PDF. It is right if it is the caption that the reviewer typed."""
    files = json_files(data_dir / stage)
    rows: dict[str, list[dict]] = {}
    truth: dict[str, dict[str, GtCaption]] = {}
    hashes: dict[str, str] = {}
    pdfs = pdf_files(data_dir) if use_pdf else {}
    with ThreadPoolExecutor(4) as pool:  # each one waits for its own pdftotext
        pages = dict(zip(docs, pool.map(lambda d: read_pages(pdfs[d]) if d in pdfs else [], docs)))
    for d in docs:
        gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", data_dir / BASE_STAGE, [d])
        truth[d] = gt[d].captions if d in gt else {}
        doc = json.loads(files[d].read_text())
        hashes[d], pdf = content_hash(doc), find_captions(doc, pages.pop(d))
        doc = pdf.doc
        rows[d] = doc_rows(d, doc, pdf)
        texts = {t["self_ref"]: t["text"] for t in doc["texts"]}
        for r in rows[d]:
            true = truth[d].get(r["picture"])
            r["added"] = texts[r["refs"]] if pdf.added(r["refs"].split()[0]) else ""
            read = bool(r["added"] and true and not true.refs) and norm_text(r["added"]) == norm_text(true.typed)
            r["label"] = int(read or (bool(true and true.refs) and r["refs"].split() == true.refs))
            r["unclear"] = int(bool(true and true.typed) and not read and holds_part(" ".join(texts[x] for x in r["refs"].split()), true.typed))
    return rows, truth, hashes


def folds(rows: dict[str, list[dict]], hashes: dict[str, str]):
    """Leave one company out: (training docs, held-out docs), the same groups as the other two methods."""
    return cv_folds(sorted(rows), hashes)


# ---------- decision ----------


def best_blocks(rows: list[dict], probs: np.ndarray) -> dict[str, tuple[float, dict]]:
    """{picture: (probability, row)} of its most likely block (the first one if two are equal)."""
    best: dict[str, tuple[float, dict]] = {}
    for r, p in zip(rows, probs):
        if r["picture"] not in best or p > best[r["picture"]][0]:
            best[r["picture"]] = (float(p), r)
    return best


def decide(rows: list[dict], probs: np.ndarray, cutoff: float = CUTOFF, bonus: float = BONUS) -> dict[str, tuple[float, dict]]:
    """{picture: (probability, row)} of the pictures that get a caption: the best combination on each page.

    Every picture on its own would take its most likely block. With two figures below each other, both can then take the caption
    between them, and the other caption is left over. So a "Figure N" block adds the bonus once, if any picture uses it. Only a
    picture that would take a "Figure N" caption anyway gets the bonus: one below the cutoff stays without a caption, and one with a
    line of its own ("Copper") keeps it, because then the "Figure N" caption is the one of its group."""
    pages = defaultdict(list)
    for r, p in zip(rows, probs):
        pages[r["page"]].append((r, float(p)))
    out: dict[str, tuple[float, dict]] = {}
    for pairs in pages.values():
        out.update(_decide_page(pairs, _logit(cutoff), bonus))
    return out


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def _decide_page(pairs: list[tuple[dict, float]], least: float, bonus: float) -> dict[str, tuple[float, dict]]:
    alone = {}  # each picture on its own
    for r, p in pairs:
        if _logit(p) >= least and (r["picture"] not in alone or p > alone[r["picture"]][0]):
            alone[r["picture"]] = (p, r)
    figure_n = {r["refs"] for r, _ in pairs if r["figure_n"]}
    if len({r["picture"] for r, _ in pairs}) < 2 or not figure_n - {r["refs"] for _, r in alone.values()}:
        return alone  # nothing is left over
    from scipy.optimize import linear_sum_assignment

    # One row per picture. Columns: every block once, with its bonus, then for every picture its own choice without a bonus.
    pictures, blocks = list(dict.fromkeys(r["picture"] for r, _ in pairs)), list(dict.fromkeys(r["refs"] for r, _ in pairs))
    impossible = -1e6
    gain = np.full((len(pictures), len(blocks) + len(pictures)), impossible)
    chosen: dict[tuple[int, int], tuple[float, dict]] = {}
    for r, p in pairs:
        i, j = pictures.index(r["picture"]), blocks.index(r["refs"])
        switch = r["picture"] in alone and alone[r["picture"]][1]["figure_n"]
        value = _logit(p) - least + (bonus if r["figure_n"] and switch else 0.0)
        if value >= 0:
            gain[i, j], chosen[i, j] = value, (p, r)
    for i, picture in enumerate(pictures):
        gain[i, len(blocks) + i] = _logit(alone[picture][0]) - least if picture in alone else 0.0
        if picture in alone:
            chosen[i, len(blocks) + i] = alone[picture]
    return {pictures[i]: chosen[i, j] for i, j in zip(*linear_sum_assignment(-gain)) if (i, j) in chosen}


def add_caption(doc: dict, picture: dict, text: str) -> tuple[dict, str]:
    """A copy of doc with a new text block at the end of `texts`, and its ref. If the page already got this text for another
    picture, it is the same block. Docling didn't read it, so `orig` is empty, and its place is that of the picture."""
    page = picture["prov"][0]["page_no"]
    for t in reversed(doc["texts"]):
        if not t.get("orig") and t.get("text") == text and t.get("prov") and t["prov"][0]["page_no"] == page:
            return doc, t["self_ref"]
    ref = f"#/texts/{len(doc['texts'])}"
    prov = {**picture["prov"][0], "charspan": [0, len(text)]}
    new = {"self_ref": ref, "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body", "label": "caption",
           "prov": [prov], "orig": "", "text": text}  # fmt: skip
    body = {**doc["body"], "children": [*doc["body"].get("children", []), {"$ref": ref}]}
    return {**doc, "texts": [*doc["texts"], new], "body": body}, ref


def correct(doc: dict, model: Model, name: str = "",
            second_opinion: Callable[[dict, str, list[tuple[float, list[str]]]], list[str] | str | None] | None = None,
            pdf: PdfCaptions | None = None) -> tuple[dict, list[dict]]:
    """The corrected copy of a DoclingDocument (only caption links change, and captions that
    second_opinion read or that come from the PDF are added), and one prediction per picture.

    decision: caption, pass_on (caption given, but the model is unsure), read (by second_opinion), none, or not_a_figure (furniture, running header / footer).
    second_opinion: called for every picture that can have a caption, with the decision and (probability, text refs) of its blocks,
    the chosen one first, then the most likely ones. Returns the refs of the caption, [] for no caption, a text that is on the page but in no block, or None to leave the decision as it is.
    pdf: from find_captions(). Then doc is pdf.doc, and the captions from the PDF that a picture uses stay in the result."""
    rows = doc_rows(name, doc, pdf)
    probs = model.proba(rows) if rows else np.zeros(0)
    best = best_blocks(rows, probs)
    taken = decide(rows, probs, model.cutoff, model.bonus)
    in_play = {p.ref for p in pictures_in_play(doc)}
    texts = {t["self_ref"]: t.get("text", "") for t in doc.get("texts", [])}
    captions, predictions = {}, []
    for pic in doc.get("pictures", []):
        ref = pic["self_ref"]
        p, row = taken.get(ref) or best.get(ref, (0.0, None))
        given = row["refs"].split() if ref in taken else []
        decision = "not_a_figure" if ref not in in_play else "none" if not given else "caption" if p >= model.unsure else "pass_on"
        if decision != "not_a_figure" and second_opinion is not None:
            blocks = sorted(((float(q), r["refs"].split()) for r, q in zip(rows, probs) if r["picture"] == ref), key=lambda b: (b[1] != given, -b[0]))
            if (answer := second_opinion(pic, decision, blocks)) is not None:
                if isinstance(answer, str):
                    doc, ref_read = add_caption(doc, pic, answer)
                    texts[ref_read] = answer
                    given, decision = [ref_read], "read"
                else:
                    given, decision = answer, "caption" if answer else "none"
        captions[ref] = given
        predictions.append({
            "doc": name, "page": pic["prov"][0]["page_no"] if pic.get("prov") else "", "picture": ref, "decision": decision,
            "probability": round(p, 4), "refs": " ".join(given), "text": " ".join(texts[r] for r in given),
        })
    out = apply_captions(doc, captions)
    if pdf is not None:
        out, renamed = drop_unused(out, pdf.first)
        for p in predictions:
            p["refs"] = " ".join(renamed.get(r, r) for r in p["refs"].split())
    return out, predictions
