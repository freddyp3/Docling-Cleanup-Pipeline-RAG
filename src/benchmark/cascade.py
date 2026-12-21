"""Cascade benchmark: what the small local VLM and the frontier model add to the logistic regression of figure filtering.

Only reviewed pictures are scored. For each one it compares two decisions with the reviewers':
  logistic regression alone   the pipeline without a cascade: rule remove removes, keep and pass_on keep
  cascade                     the same, after the tiers answered the pictures the logistic regression passed on

Agreement = the same remove/keep decision as the reviewers (a category in FURNITURE_CATEGORIES = remove, "none" = keep).
The category itself isn't compared: only removal changes the document. "Escalated" = the logistic regression said pass_on;
"stayed unsure" = still pass_on after the cascade, so the picture is kept. A tier "decided" a picture when its answer reached
the tier's min_conf. VLM and frontier agree when both answered the same picture with the same remove/keep decision,
whatever their confidence.

Numbers: a share prints as `k/n (p %)` with one decimal, never as a bare percentage. n == 0 prints `n/a`: undefined, never
0 or 100. p is 100.0 only if k == n and 0.0 only if k == 0, otherwise at most >99.9 and at least <0.1. In the summary CSV a
share is three columns: count (k), total (n) and the unrounded share k/n, left empty when n == 0, so the column stays numeric.
A plain count has count only. Booleans in the per-picture CSV are 0/1.

The answers of the tiers are kept in a JSON-lines file (JsonlAnswers), so an interrupted run never asks a model twice.

run(): the documents of a split -> predictions of the logistic regression, made exactly as in src.pipeline -> the reviewed
ones go through the cascade -> score. Dev documents get a model trained without their company, test documents the trained one.
"""

from __future__ import annotations

import csv
import fcntl
import gc
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from src.cascade.cascade import COUNTS, Cascade, answer_key
from src.cascade.question import make_question
from src.cascade.types import Answer, AnswerStore, Tier
from src.config import Settings
from src.filtering import model as filtering
from src.filtering.apply import predict
from src.filtering.features import doc_rows, load_keywords
from src.pipeline.__main__ import read_document
from src.pipeline.steps import MODELS
from src.review_tool import FURNITURE_CATEGORIES

from .figures import load_ground_truth
from .tables import json_files, load_splits

MODEL_FILE = MODELS / f"{filtering.MODEL_NAME}.json"
ANSWERS_FILE = "cascade_answers.jsonl"
NO_TIERS = "the cascade benchmark has no model to ask: set VLM_ENABLED or FRONTIER_ENABLED to true"

PICTURE_COLUMNS = ["doc", "ref", "page", "truth", "should_remove", "has_image", "lr_rule", "lr_top", "lr_p_top", "lr_removes",
                   "rule", "top", "tier", "removes", "lr_agrees", "cascade_agrees", "vlm_label", "vlm_confidence", "vlm_model",
                   "frontier_label", "frontier_confidence", "frontier_model"]  # fmt: skip
SUMMARY_COLUMNS = ["split", "measure", "lr_count", "lr_total", "lr_share", "cascade_count", "cascade_total", "cascade_share"]
TEXT_KEYS = ("key", "tier", "model", "label")  # of a stored answer, next to its confidence


# ---------- answer store ----------


class JsonlAnswers:
    """An AnswerStore in a JSON-lines file: one line per answer (key, tier, model, label, confidence), later lines win.

    Every put is one write of a whole line, so a killed run loses nothing it put. A last line without a newline was cut by a
    crash: it is removed on open, and that picture is asked again. A complete line that isn't an answer means the file was
    edited: that stops with the line number, but never shows the line. A run holds an exclusive lock on the file, so two
    runs on the same --out can't mix their lines. No fsync: a power cut costs a few calls, never a wrong answer.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = open(path, "a+b", buffering=0)  # noqa: SIM115 (stays open for the run); unbuffered: each write is one system call
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._file.close()
            raise SystemExit(f"another run of the cascade benchmark uses {path}; wait for it to end or use another --out") from None
        try:
            self._answers = self._read()
        except BaseException:
            self._file.close()
            raise

    def _read(self) -> dict[str, Answer]:
        self._file.seek(0)
        data = self._file.readall()
        complete = data.rfind(b"\n") + 1  # everything after the last newline is a half-written line
        answers = {}
        for number, line in enumerate(data[:complete].splitlines(), start=1):
            try:
                row = json.loads(line)
                confidence = row["confidence"]
                if not all(isinstance(row[k], str) for k in TEXT_KEYS) or type(confidence) not in (int, float):
                    raise ValueError
                answers[row["key"]] = Answer(row["label"], float(confidence), row["tier"], row["model"])
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError):  # the message would show the line: say only where it is
                raise SystemExit(f"{self.path}, line {number}: not a stored answer (was the file edited?); "
                                 "remove that line, or the file to ask every model again") from None
        if complete < len(data):
            self._file.truncate(complete)
        return answers

    def get(self, key: str) -> Answer | None:
        return self._answers.get(key)

    def put(self, key: str, answer: Answer) -> None:
        row = {"key": key, "tier": answer.tier, "model": answer.model, "label": answer.label, "confidence": float(answer.confidence)}
        self._file.write(json.dumps(row).encode() + b"\n")
        self._answers[key] = answer

    def close(self) -> None:
        self._file.close()  # also releases the lock

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------- scoring ----------


@dataclass(frozen=True)
class Picture:
    """One reviewed picture: the reviewers' category, the logistic regression's prediction, and the cascade's result.

    rule, top: after the cascade (the same as lr_rule, lr_top when the cascade didn't decide). tier: "lr", a tier's name,
    or "" when the picture stayed unsure. page: None if Docling gave the picture no position. vlm, frontier: the stored answers that the cascade went through, None if none.
    """

    doc: str
    ref: str
    page: int | None
    truth: str
    has_image: bool
    lr_rule: str
    lr_top: str
    lr_p_top: float
    rule: str
    top: str
    tier: str
    vlm: Answer | None
    frontier: Answer | None

    @property
    def should_remove(self) -> bool:
        return self.truth in FURNITURE_CATEGORIES

    @property
    def lr_removes(self) -> bool:
        return self.lr_rule == "remove"  # keep and pass_on keep the picture

    @property
    def removes(self) -> bool:
        return self.rule == "remove"

    @property
    def lr_agrees(self) -> bool:
        return self.lr_removes == self.should_remove

    @property
    def cascade_agrees(self) -> bool:
        return self.removes == self.should_remove


@dataclass(frozen=True)
class Share:
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    def __str__(self) -> str:
        if not self.n:
            return "n/a"
        p = f"{100 * self.k / self.n:.1f}"
        if self.k != self.n and p == "100.0":
            p = ">99.9"
        elif self.k and p == "0.0":
            p = "<0.1"
        return f"{self.k}/{self.n} ({p} %)"


@dataclass(frozen=True)
class Row:
    """One measure of the report. Per side a count, a Share, or None where the measure doesn't apply to that side."""

    measure: str
    lr: int | Share | None
    cascade: int | Share | None


def share(pictures: Iterable[Picture], agrees) -> Share:
    pictures = list(pictures)
    return Share(sum(1 for p in pictures if agrees(p)), len(pictures))


def score(pictures: Sequence[Picture], tiers: Sequence[str]) -> list[Row]:
    """The measures of the report, in its order. tiers: the names of the tiers in the run, in the order they are asked."""
    for p in pictures:
        if p.tier not in ("lr", "", *tiers):
            raise ValueError(f"{p.doc} {p.ref}: decided by {p.tier!r}, which isn't in the run")
    lr_decided = [p for p in pictures if p.lr_rule != "pass_on"]
    escalated = [p for p in pictures if p.lr_rule == "pass_on"]
    unsure = [p for p in pictures if p.rule == "pass_on"]
    lr_agrees, cascade_agrees = (lambda p: p.lr_agrees), (lambda p: p.cascade_agrees)
    figures = [p for p in pictures if not p.should_remove]
    furniture = [p for p in pictures if p.should_remove]

    rows = [
        Row("reviewed pictures", len(pictures), len(pictures)),
        Row("decided by logistic regression", len(lr_decided), sum(1 for p in pictures if p.tier == "lr")),
        *(Row(f"decided by {t}", None, sum(1 for p in pictures if p.tier == t)) for t in tiers),
        Row("stayed unsure, kept", len(escalated), len(unsure)),
        Row("of which without an image", sum(1 for p in escalated if not p.has_image), sum(1 for p in unsure if not p.has_image)),
        Row("agreement with the reviewers, all", share(pictures, lr_agrees), share(pictures, cascade_agrees)),
        Row("agreement, decided by logistic regression", share(lr_decided, lr_agrees),
            share((p for p in pictures if p.tier == "lr"), cascade_agrees)),
        *(Row(f"agreement, decided by {t}", None, share((p for p in pictures if p.tier == t), cascade_agrees)) for t in tiers),
        Row("agreement, stayed unsure", share(escalated, lr_agrees), share(unsure, cascade_agrees)),
        Row("agreement, escalated pictures only", share(escalated, lr_agrees), share(escalated, cascade_agrees)),
        Row("real figures removed (of the real figures)", share(figures, lambda p: p.lr_removes), share(figures, lambda p: p.removes)),
        Row("furniture left in (of the furniture)", share(furniture, lambda p: not p.lr_removes),
            share(furniture, lambda p: not p.removes)),
    ]
    if "vlm" in tiers and "frontier" in tiers:
        both = [p for p in pictures if p.vlm is not None and p.frontier is not None]
        same = lambda p: (p.vlm.label == "none") == (p.frontier.label == "none")
        rows.append(Row("VLM and frontier give the same decision", None, share(both, same)))
    return rows


# ---------- report ----------


def cell(value: int | Share | None) -> str:
    return "" if value is None else str(value)


def format_header(split: str, documents: int, reviewed: int, tiers: Sequence[Tier]) -> str:
    """Printed before the first call, so a run that would send pictures to the frontier model can still be stopped."""
    lines = [f"Cascade benchmark, split = {split}: {documents} documents, {reviewed} reviewed pictures"]
    lines += [f"  tier {t.name} ({t.model}, min_conf {t.min_conf:g})" for t in tiers]
    return "\n".join(lines)


def format_report(rows: Sequence[Row], tiers: Sequence[str], counts: Mapping[str, int]) -> str:
    """The side-by-side table, then the calls of this run per tier. counts: the resolve counters, summed over documents."""
    cells = [["measure", "logistic regression alone", "cascade"], *([r.measure, cell(r.lr), cell(r.cascade)] for r in rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(3)]
    line = lambda row: (row[0].ljust(widths[0]) + "".join("  " + v.rjust(w) for v, w in zip(row[1:], widths[1:]))).rstrip()
    out = [line(cells[0]), "-" * len(line(cells[0])), *(line(row) for row in cells[1:]), ""]
    for t in tiers:
        out.append(f"{t}: asked {counts.get(f'asked_{t}', 0)}, solved {counts.get(f'solved_{t}', 0)}, "
                   f"failed {counts.get(f'failed_{t}', 0)}")
    out.append(f"answers remembered from before: {counts.get('remembered', 0)}")
    return "\n".join(out)


def csv_cells(value: int | Share | None) -> list:
    if value is None:
        return ["", "", ""]
    if isinstance(value, Share):
        return [value.k, value.n, "" if value.value is None else value.value]
    return [value, "", ""]


def answer_cells(answer: Answer | None) -> list:
    return ["", "", ""] if answer is None else [answer.label, answer.confidence, answer.model]


def write_csvs(out_dir: Path, split: str, pictures: Sequence[Picture], rows: Sequence[Row], counts: Mapping[str, int]) -> list[Path]:
    """cascade_<split>_pictures.csv (one row per reviewed picture) and cascade_<split>_summary.csv (the report's measures,
    then the call counters as counts of the cascade side)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_picture = out_dir / f"cascade_{split}_pictures.csv"
    with by_picture.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PICTURE_COLUMNS)
        for p in pictures:
            w.writerow([p.doc, p.ref, p.page, p.truth, int(p.should_remove), int(p.has_image), p.lr_rule, p.lr_top, p.lr_p_top,
                        int(p.lr_removes), p.rule, p.top, p.tier, int(p.removes), int(p.lr_agrees), int(p.cascade_agrees),
                        *answer_cells(p.vlm), *answer_cells(p.frontier)])

    summary = out_dir / f"cascade_{split}_summary.csv"
    with summary.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLUMNS)
        for r in rows:
            w.writerow([split, r.measure, *csv_cells(r.lr), *csv_cells(r.cascade)])
        for name in COUNTS:
            w.writerow([split, name, *csv_cells(None), *csv_cells(counts.get(name, 0))])
    return [by_picture, summary]


# ---------- run on documents ----------


def check_data(data_dir: Path, splits_path: Path, split: str) -> tuple[list[str], dict[str, Path], dict[str, dict[str, str]]]:
    """(documents of the split, {document: raw JSON}, {document: {picture: the reviewers' category}}), or a message that says
    what is missing. Comes before everything else: nothing is read from .env, written, trained or asked if data is missing."""
    if not splits_path.is_file():
        raise SystemExit(f"splits file not found: {splits_path}")
    docs = load_splits(splits_path)[split]
    raw = data_dir / "01_raw_docling"
    if not raw.is_dir():
        raise SystemExit(f"folder not found: {raw} (the cascade benchmark needs the raw Docling JSONs with their images: "
                         "point --data at the folder that has 01_raw_docling)")
    files = json_files(raw)
    if missing := [d for d in docs if d not in files]:
        raise SystemExit(f"{len(missing)} documents of split '{split}' are not in {raw}: {missing[:3]}")
    annotations = data_dir / "03_manual_refined" / "annotations"
    truth = load_ground_truth(annotations, docs)
    if not truth:
        raise SystemExit(f"no reviewed picture for split '{split}' in {annotations}")
    if split == "test" and not MODEL_FILE.is_file():
        raise SystemExit(f"trained model not found: {MODEL_FILE}")
    return docs, files, truth


def load_tiers() -> list[Tier]:
    settings = Settings.load()
    if not (settings.vlm_enabled or settings.frontier_enabled):
        raise SystemExit(NO_TIERS)
    return Cascade.from_settings(settings).tiers


def models_for(data_dir: Path, docs: list[str], files: Mapping[str, Path], split: str) -> dict[str, filtering.Model]:
    """{document: its figure model}. Test: the trained model. Dev: one trained without the document's company, with the same
    groups as src.pipeline.folds (companies that filed the same report are one group)."""
    if split == "test":
        return dict.fromkeys(docs, filtering.Model.load(MODEL_FILE))
    keywords = load_keywords(data_dir)
    truth = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    rows, hashes = {}, {}
    for d in docs:
        doc = read_document(files[d])
        rows[d], hashes[d] = doc_rows(d, doc, {}, keywords), filtering.content_hash(doc)
        del doc  # a document with its images is big: never two at once
        gc.collect()
    models = {}
    for train, held_out in filtering.cv_folds(docs, hashes):
        models.update(dict.fromkeys(held_out, filtering.fit({d: rows[d] for d in train}, truth, keywords)))
    return models


def stored_answers(doc: dict, picture: dict, prediction: dict, tiers: Sequence[Tier], store: AnswerStore) -> dict[str, Answer]:
    """{tier: its answer} for the tiers that the cascade went through, in its order, up to the first that was sure enough.
    Only looks them up. prediction: the logistic regression's, before the cascade."""
    question = make_question(doc, picture, prediction)
    found: dict[str, Answer] = {}
    if question is None:
        return found
    for tier in tiers:
        if (answer := store.get(answer_key(tier, question))) is not None:
            found[tier.name] = answer
            if answer.confidence >= tier.min_conf:
                break
    return found


def collect(doc_name: str, doc: dict, model: filtering.Model, truth: Mapping[str, str], cascade: Cascade,
            store: AnswerStore) -> tuple[list[Picture], Counter]:
    """The reviewed pictures of one document, in its order, and the cascade's counters. truth: {picture: category}.
    store: the one that the cascade puts its answers in. Pictures that nobody reviewed are never asked."""
    if unknown := truth.keys() - {p["self_ref"] for p in doc["pictures"]}:
        raise SystemExit(f"{doc_name}: reviewed picture {min(unknown)} is not in the document")
    done = {p["self_ref"] for p in doc["pictures"] if p.get("content_layer") == "furniture"}
    rows = doc_rows("", doc, {}, model.keywords)  # of all pictures: the features count repeats
    before = {p["ref"]: p for p in predict(model, rows) if p["ref"] in truth and p["ref"] not in done}
    resolved, counts = cascade.resolve(doc, list(before.values()))
    after = {p["ref"]: p for p in resolved}
    pictures = []
    for picture in doc["pictures"]:
        ref = picture["self_ref"]
        if ref not in truth:
            continue
        # Not predicted: clean() leaves these as they are, so furniture stays removed and one without a position stays in.
        untouched = {"rule": "remove" if ref in done else "keep", "top": "", "p_top": 0.0}
        lr, end = before.get(ref, untouched), after.get(ref, untouched)
        answers = stored_answers(doc, picture, lr, cascade.tiers, store) if lr["rule"] == "pass_on" else {}
        pictures.append(Picture(
            doc=doc_name, ref=ref, page=picture["prov"][0]["page_no"] if picture.get("prov") else None, truth=truth[ref],
            has_image=(picture.get("image") or {}).get("uri", "").startswith("data:"),
            lr_rule=lr["rule"], lr_top=lr["top"], lr_p_top=lr["p_top"], rule=end["rule"], top=end["top"],
            tier=end.get("tier", "" if end["rule"] == "pass_on" else "lr"),
            vlm=answers.get("vlm"), frontier=answers.get("frontier"),
        ))  # fmt: skip
    return pictures, counts


def run(data_dir: Path, splits_path: Path, split: str, out_dir: Path, tiers: list[Tier] | None = None,
        log: Callable[[str], None] = print) -> list[Row]:
    """tiers: None takes those that are switched on in the settings."""
    docs, files, truth = check_data(data_dir, splits_path, split)
    tiers = load_tiers() if tiers is None else tiers
    if not tiers:
        raise SystemExit(NO_TIERS)
    log(format_header(split, len(truth), sum(map(len, truth.values())), tiers))
    names = [t.name for t in tiers]
    pictures: list[Picture] = []
    counts = Counter(dict.fromkeys(COUNTS, 0))
    with JsonlAnswers(out_dir / ANSWERS_FILE) as store:
        models = models_for(data_dir, docs, files, split)
        cascade = Cascade(tiers, store)
        for d in truth:
            doc = read_document(files[d])
            found, asked = collect(d, doc, models[d], truth[d], cascade, store)
            pictures += found
            counts.update(asked)
            del doc
            gc.collect()
        rows = score(pictures, names)
        log("\n" + format_report(rows, names, counts))
        for path in write_csvs(out_dir, split, pictures, rows, counts):  # still locked: another run writes the same files
            log(f"[csv] {path}")
    return rows
