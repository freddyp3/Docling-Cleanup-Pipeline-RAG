"""Feature dump for figure filtering v1, built one category at a time.

One row per picture in raw Docling (01_raw_docling), with its ground-truth label from
03_manual_refined/annotations ("" if the picture has no decision). Each row is one picture's
feature vector; the whole CSV is the feature matrix X plus the label column y.

So far: the header_footer features.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.benchmark.figures import load_ground_truth
from src.review_tool.cache import dhash, to_topleft

NEAR_FRAC = 0.10  # "near the picture": within 10% of the page height, in any direction
BOX_TOL = 0.02  # same box: every edge within 2% of the page width / height
HASH_BITS = 5  # same image: dHash at most 5 of 64 bits apart (the review tool's grouping threshold)

ID_COLUMNS = ["doc", "ref", "page", "n_pages", "label"]
HEADER_FOOTER_COLUMNS = [
    # position (fractions of the page, origin top-left)
    "x0", "y0", "x1", "y1", "x_center", "y_center", "edge_dist",
    # size and shape
    "width", "height", "area", "aspect",
    # repetition
    "repeat_box_pages", "repeat_box_share", "repeat_hash_pages", "repeat_hash_share",
    # context from Docling
    "near_page_header_footer", "has_caption",
]  # fmt: skip
COLUMNS = ID_COLUMNS + HEADER_FOOTER_COLUMNS


@dataclass
class Box:
    """[x0, y0, x1, y1] in points, origin top-left, on a page of size w x h."""

    x0: float
    y0: float
    x1: float
    y1: float
    w: float
    h: float

    def norm(self) -> tuple[float, float, float, float]:
        return self.x0 / self.w, self.y0 / self.h, self.x1 / self.w, self.y1 / self.h

    def distance(self, other: Box) -> float:
        """Gap between the two rectangles in points (0 if they touch or overlap)."""
        dx = max(0.0, other.x0 - self.x1, self.x0 - other.x1)
        dy = max(0.0, other.y0 - self.y1, self.y0 - other.y1)
        return math.hypot(dx, dy)


@dataclass
class Pic:
    ref: str
    page: int
    box: Box
    hash: int | None
    has_caption: bool


def _box(item: dict, doc: dict) -> tuple[int, Box]:
    prov = item["prov"][0]
    size = doc["pages"][str(prov["page_no"])]["size"]
    x0, y0, x1, y1 = to_topleft(prov["bbox"], size["height"])
    return prov["page_no"], Box(x0, y0, x1, y1, size["width"], size["height"])


def _hash(pic: dict) -> int | None:
    uri = (pic.get("image") or {}).get("uri", "")
    if not uri.startswith("data:"):
        return None
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as img:
        return dhash(img)


def load_pictures(doc: dict) -> list[Pic]:
    out = []
    for p in doc["pictures"]:
        if not p.get("prov"):
            continue
        page, box = _box(p, doc)
        out.append(Pic(p["self_ref"], page, box, _hash(p), bool(p.get("captions"))))
    return out


def same_box(a: Box, b: Box) -> bool:
    return all(abs(u - v) <= BOX_TOL for u, v in zip(a.norm(), b.norm()))


def same_image(a: int | None, b: int | None) -> bool:
    return a is not None and b is not None and (a ^ b).bit_count() <= HASH_BITS


def header_footer_features(pic: Pic, pics: list[Pic], header_boxes: dict[int, list[Box]], n_pages: int) -> dict:
    x0, y0, x1, y1 = pic.box.norm()
    w, h = x1 - x0, y1 - y0
    # Repeats are counted in pages: two matches on the same page count once.
    others = [q for q in pics if q.page != pic.page]
    box_pages = {q.page for q in others if same_box(pic.box, q.box)}
    hash_pages = {q.page for q in others if same_image(pic.hash, q.hash)}
    near = NEAR_FRAC * pic.box.h
    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "x_center": (x0 + x1) / 2,
        "y_center": (y0 + y1) / 2,
        "edge_dist": min(y0, 1 - y1),  # to the nearest top or bottom edge
        "width": w,
        "height": h,
        "area": w * h,
        "aspect": (pic.box.x1 - pic.box.x0) / max(pic.box.y1 - pic.box.y0, 1e-6),  # in points: width / height
        "repeat_box_pages": len(box_pages),
        "repeat_box_share": len(box_pages) / n_pages,
        "repeat_hash_pages": len(hash_pages),
        "repeat_hash_share": len(hash_pages) / n_pages,
        "near_page_header_footer": int(any(pic.box.distance(t) <= near for t in header_boxes.get(pic.page, []))),
        "has_caption": int(pic.has_caption),
    }


def doc_rows(stem: str, doc: dict, labels: dict[str, str]) -> list[dict]:
    pics = load_pictures(doc)
    n_pages = len(doc["pages"])
    header_boxes: dict[int, list[Box]] = {}
    for t in doc["texts"]:
        if t.get("label") in ("page_header", "page_footer") and t.get("prov"):
            page, box = _box(t, doc)
            header_boxes.setdefault(page, []).append(box)
    rows = []
    for pic in pics:
        row = {"doc": stem, "ref": pic.ref, "page": pic.page, "n_pages": n_pages, "label": labels.get(pic.ref, "")}
        row.update(header_footer_features(pic, pics, header_boxes, n_pages))
        rows.append(row)
    return rows


def dump(data_dir: Path, docs: list[str], out: Path, log=print) -> Path:
    gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for stem in docs:
            doc = json.loads((data_dir / "01_raw_docling" / f"{stem}.json").read_text())
            for row in doc_rows(stem, doc, gt.get(stem, {})):
                writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
                counts[row["label"] or "(no decision)"] = counts.get(row["label"] or "(no decision)", 0) + 1
            log(f"[features] {stem}")
    log(f"[features] {out}: {sum(counts.values())} pictures, " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return out
