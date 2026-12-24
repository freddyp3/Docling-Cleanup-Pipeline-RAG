"""The three steps in order: figure filtering -> caption correction -> table merging.

clean() reads nothing but the document, its PDF and the trained models it is given: no labels, no other documents. With a
cascade, every step also asks other models about what its logistic regression isn't sure about.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.captioning import model as captioning
from src.captioning.assign import apply_captions
from src.captioning.pdf_text import find_captions, read_pages
from src.filtering import model as filtering
from src.filtering.apply import annotate, predict
from src.filtering.features import doc_rows
from src.merging import model as merging
from src.merging.apply import merge_doc

if TYPE_CHECKING:  # the pipeline works without the cascade and its packages
    from src.cascade.cascade import Cascade

MODELS = Path(__file__).resolve().parents[2] / "models"


@dataclass
class Models:
    """The trained model of each step."""

    figures: filtering.Model
    captions: captioning.Model
    tables: merging.Model

    @classmethod
    def load(cls, folder: Path = MODELS) -> Models:
        steps = (filtering, captioning, merging)
        files = [folder / f"{step.MODEL_NAME}.json" for step in steps]
        if missing := [str(f) for f in files if not f.is_file()]:
            raise SystemExit("trained model not found: " + ", ".join(missing))
        return cls(*[step.Model.load(f) for step, f in zip(steps, files)])


def clean(doc: dict, models: Models, cascade: Cascade | None = None, pdf: Path | None = None) -> tuple[dict, dict]:
    """The cleaned copy of a DoclingDocument, and a summary: counts, and the pages a person should look at.

    With a cascade, the summary also says what each of its tiers did. pdf: the report itself. Its text has captions that
    Docling didn't read, and the cascade makes page images from it if the JSON has none.
    """
    # 1. Figure filtering. Pictures that are already furniture (from an earlier run) are left as they are.
    done = {p["self_ref"] for p in doc["pictures"] if p.get("content_layer") == "furniture"}
    pictures = [p for p in predict(models.figures, doc_rows("", doc, {}, models.figures.keywords)) if p["ref"] not in done]
    run = cascade.start(pdf) if cascade is not None else None
    if run:
        pictures = run.figures(doc, pictures)
    removed = [p for p in pictures if p["rule"] == "remove"]
    # First move the caption text of a removed picture out of it: docling-core prints no text that is inside a removed picture.
    filtered = annotate(apply_captions(doc, {p["ref"]: [] for p in removed}), removed)

    # 2. Caption correction, for the pictures that are left.
    pages = read_pages(pdf) if pdf is not None else []
    found = find_captions(filtered, pages) if pages else None
    start = found.doc if found else filtered  # with the captions from the PDF. Those that no picture uses are taken out again.
    captioned, captions = captioning.correct(start, models.captions, second_opinion=run.captions(start) if run else None, pdf=found)

    # 3. Table merging. Tables of contents are skipped: Docling labels them `document_index`.
    contents = {t["self_ref"] for t in doc["tables"] if t.get("label") == "document_index"}
    merged, chains, pairs = merge_doc(captioned, models.tables, contents, note=False,
                                      second_opinion=run.tables(captioned) if run else None)

    kinds = Counter(p["top"] for p in removed)
    tables = {t["self_ref"]: t for t in captioned["tables"]}
    uneven = [chain for chain in chains if len({tables[ref]["data"].get("num_cols") for ref in chain}) > 1]
    return merged, {
        "pages": len(doc["pages"]),
        "pictures": len(doc["pictures"]),
        **{f"removed_{kind}": kinds[kind] for kind in filtering.CATEGORIES},
        "unsure_pictures": [p["page"] for p in pictures if p["rule"] == "pass_on"],
        "captions_changed": sum(a["captions"] != b["captions"] for a, b in zip(filtered["pictures"], captioned["pictures"])),
        "unsure_captions": [c["page"] for c in captions if c["decision"] == "pass_on"],
        **({"pdf_captions": [c["page"] for c in captions if c["decision"] != "read" and any(map(found.added, c["refs"].split()))]} if found else {}),
        "tables": len(doc["tables"]),
        "tables_after": len(merged["tables"]),
        "pieces_joined": sum(len(chain) for chain in chains),
        "joined_tables": len(chains),
        "unsure_tables": [p["page_a"] for p in pairs if p["decision"] == "pass_on"],
        "uneven_tables": [tables[chain[0]]["prov"][0]["page_no"] for chain in uneven],
        **({"read_captions": [c["page"] for c in captions if c["decision"] == "read"], **run.counts} if run else {}),
    }
