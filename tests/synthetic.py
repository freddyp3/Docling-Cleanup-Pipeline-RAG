"""Made-up reports in Docling's JSON format, with labels, for tests that run a whole method from the command line.

Each report has the kinds of pictures that real ones have: a logo and cover art on page 1, a small image in every page
header, captioned figures, and a signature next to a name with credentials on the last page. Sizes, places and images vary
with the seed, and some pictures are ambiguous on purpose, so a model trained on a few of these reports isn't always sure.
"""

from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

W, H = 612.0, 792.0
KEYWORDS = ["Prepared by:", "Prepared for:", "Technical Report"]


def _png(kind: str, rng: random.Random) -> str:
    """A small image: `art` and `figure` are coloured, `signature` is a dark line on white, `logo` two flat shapes."""
    img = Image.new("RGB", (64, 48), "white")
    draw = ImageDraw.Draw(img)

    def colour() -> tuple[int, int, int]:
        return rng.randrange(230), rng.randrange(230), rng.randrange(230)

    if kind == "signature":
        points = [(x, rng.randrange(12, 36)) for x in range(4, 62, 6)]
        draw.line(points, fill=(30, 30, 30), width=1)
    elif kind == "logo":
        draw.rectangle((4, 8, 28, 40), fill=colour())
        draw.ellipse((32, 8, 60, 40), fill=colour())
    else:
        for x in range(0, 64, 8):
            for y in range(0, 48, 8):
                draw.rectangle((x, y, x + 7, y + 7), fill=colour())
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def report(name: str, seed: int, pages: int = 14) -> tuple[dict, dict[str, str]]:
    """(the document, {picture ref: label}). Boxes are given from the top left and stored like Docling, from the bottom left."""
    rng = random.Random(seed)
    texts: list[dict] = []
    pictures: list[dict] = []
    labels: dict[str, str] = {}

    def prov(page: int, x: float, y: float, w: float, h: float) -> list[dict]:
        box = {"l": x, "t": H - y, "r": x + w, "b": H - y - h, "coord_origin": "BOTTOMLEFT"}
        return [{"page_no": page, "bbox": box, "charspan": [0, 0]}]

    def text(page: int, y: float, words: str, label: str = "text") -> str:
        ref = f"#/texts/{len(texts)}"
        texts.append({"self_ref": ref, "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body", "label": label,
                      "prov": prov(page, 72, y, 400, 12), "orig": words, "text": words})  # fmt: skip
        return ref

    def picture(page: int, x: float, y: float, w: float, h: float, uri: str, label: str, caption: str | None = None) -> None:
        ref = f"#/pictures/{len(pictures)}"
        pictures.append({"self_ref": ref, "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body", "label": "picture",
                         "prov": prov(page, x, y, w, h), "captions": [{"$ref": caption}] if caption else [], "references": [],
                         "footnotes": [], "image": {"mimetype": "image/png", "dpi": 72, "size": {"width": 64, "height": 48}, "uri": uri},
                         "annotations": []})  # fmt: skip
        labels[ref] = label

    header = _png("logo", rng)
    text(1, 200, "Technical Report", "section_header")
    text(1, 330, f"Prepared for: Example {seed} Corp.")
    picture(1, 80, 345, rng.uniform(70, 130), rng.uniform(40, 70), _png("logo", rng), "logo")
    picture(1, 0, 450, W, rng.uniform(220, 330), _png("art", rng), "decorative")
    for page in range(2, pages + 1):
        picture(page, 500, 20, 60, 28, header, "header_footer")
        text(page, 90, f"Paragraph on page {page} about example property {seed}.")
    for n, page in enumerate(sorted(rng.sample(range(3, pages), 6)), 1):
        top, height = rng.uniform(130, 200), rng.uniform(150, 380)
        caption = text(page, top + height + 8, f"Figure {n}: Example map {n}", "caption") if n % 3 else None
        picture(page, 90, top, rng.uniform(150, 430), height, _png("figure", rng), "none", caption)
    # Ambiguous: pictures that look and sit alike have another label from report to report
    picture(1, 400, 345, rng.uniform(70, 130), rng.uniform(40, 70), _png("logo", rng), "none" if seed % 2 else "logo")
    picture(pages, 320, 400, rng.uniform(90, 150), rng.uniform(40, 60), _png("signature", rng), "none" if seed % 2 else "other")
    picture(2, 100, rng.uniform(200, 400), 90, 60, _png("signature", rng), "none")
    picture(pages - 1, 80, 22, 70, 30, _png("logo", rng), rng.choice(["header_footer", "logo"]))
    text(pages, 300, "Certificate of Qualified Person", "section_header")
    text(pages, 470, "Jane Doe, P.Geo.")
    picture(pages, 80, 400, rng.uniform(90, 150), rng.uniform(40, 60), _png("signature", rng), "other")

    order = [*texts, *pictures]
    doc = {
        "schema_name": "DoclingDocument",
        "version": "1.10.0",
        "name": name,
        "origin": {"mimetype": "application/pdf", "binary_hash": seed, "filename": f"{name}.pdf"},
        "furniture": {"self_ref": "#/furniture", "children": [], "content_layer": "furniture", "name": "_root_", "label": "unspecified"},
        "body": {"self_ref": "#/body", "children": [{"$ref": item["self_ref"]} for item in order], "content_layer": "body",
                 "name": "_root_", "label": "unspecified"},
        "groups": [], "texts": texts, "pictures": pictures, "tables": [], "key_value_items": [], "form_items": [],
        "pages": {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in range(1, pages + 1)},
    }  # fmt: skip
    return doc, labels


def write_data(data: Path, names: list[str]) -> None:
    """The folders that the methods read: 01_raw_docling, and 03_manual_refined with the labels and the logo keywords."""
    annotations = data / "03_manual_refined" / "annotations"
    annotations.mkdir(parents=True)
    (data / "01_raw_docling").mkdir()
    (data / "03_manual_refined" / "logo_keywords.json").write_text(json.dumps({"keywords": KEYWORDS, "reviewed": {}}))
    for seed, name in enumerate(names, 1):
        doc, labels = report(name, seed)
        (data / "01_raw_docling" / f"{name}.json").write_text(json.dumps(doc, indent=2))
        (annotations / f"{name}.json").write_text(json.dumps({"doc": name, "pictures": {r: {"furniture": v} for r, v in labels.items()}}))
