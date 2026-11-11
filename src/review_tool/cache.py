"""Builds a slim per-document cache from the Docling JSONs.

The Docling JSONs are ~26 MB each, mostly base64 images. The cache keeps only
what the review tool needs (boxes, labels, caption links, text) and writes each
picture's PNG to disk once, so the UI can load a document instantly.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

CACHE_VERSION = 2
TEXT_MAX_CHARS = 400


def doc_stems(data_dir: Path) -> list[str]:
    """Document names, taken from the 02_post_processed folder."""
    return sorted(p.stem for p in (data_dir / "02_post_processed").glob("*.json"))


def to_topleft(bbox: dict, page_height: float) -> list[float]:
    """Docling bbox -> [x0, y0, x1, y1] with the origin at the top-left of the page."""
    if bbox.get("coord_origin", "BOTTOMLEFT") == "BOTTOMLEFT":
        return [bbox["l"], page_height - bbox["t"], bbox["r"], page_height - bbox["b"]]
    return [bbox["l"], bbox["t"], bbox["r"], bbox["b"]]


def dhash(img: Image.Image) -> int:
    """64-bit difference hash: near-identical images get hashes a few bits apart."""
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    px = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _ref_list(refs: list[dict]) -> list[str]:
    return [r["$ref"] for r in refs]


ITEM_COLLECTIONS = ("texts", "pictures", "tables", "groups", "key_value_items", "form_items")


def reading_order(doc: dict) -> list[dict]:
    """Items in Docling reading order: body.children, then furniture.children, walked depth-first.

    Groups (lists, key-value areas) are not listed themselves; their children are, one level
    deeper. `layer` is the item's own content_layer: Docling keeps page headers/footers and
    furniture pictures in the body tree and marks them with content_layer "furniture".
    """
    by_ref = {it["self_ref"]: it for name in ITEM_COLLECTIONS for it in doc.get(name, [])}
    out: list[dict] = []
    seen: set[str] = set()

    def walk(node: dict, depth: int, tree: str) -> None:
        for child in node.get("children", []):
            ref = child["$ref"]
            item = by_ref.get(ref)
            if item is None or ref in seen:
                continue
            seen.add(ref)
            if item.get("prov"):
                entry = {
                    "ref": ref,
                    "label": item.get("label", ""),
                    "layer": "furniture" if tree == "furniture" else item.get("content_layer", "body"),
                    "depth": depth,
                    "page": item["prov"][0]["page_no"],
                }
                data = item.get("data")
                if isinstance(data, dict) and "num_rows" in data:
                    entry["text"] = f"{data['num_rows']} rows × {data.get('num_cols', '?')} columns"
                out.append(entry)
            walk(item, depth + 1, tree)

    walk(doc.get("body", {}), 0, "body")
    walk(doc.get("furniture", {}), 0, "furniture")
    return out


def build_doc(data_dir: Path, stem: str, thumbs_dir: Path) -> dict:
    raw = json.loads((data_dir / "01_raw_docling" / f"{stem}.json").read_text())
    post = json.loads((data_dir / "02_post_processed" / f"{stem}.json").read_text())

    pages = {int(k): [v["size"]["width"], v["size"]["height"]] for k, v in post["pages"].items()}
    raw_pics = {p["self_ref"]: p for p in raw["pictures"]}

    thumbs_dir.mkdir(parents=True, exist_ok=True)
    pictures = []
    for idx, pic in enumerate(post["pictures"]):
        prov = pic["prov"][0]
        page = prov["page_no"]
        pw, ph = pages[page]
        bbox = to_topleft(prov["bbox"], ph)

        png = base64.b64decode(pic["image"]["uri"].split(",", 1)[1])
        (thumbs_dir / f"{idx}.png").write_bytes(png)
        img = Image.open(io.BytesIO(png))
        img.load()

        raw_pic = raw_pics.get(pic["self_ref"], {})
        pictures.append(
            {
                "idx": idx,
                "ref": pic["self_ref"],
                "page": page,
                "bbox": bbox,
                "area_frac": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (pw * ph),
                "img_w": img.width,
                "img_h": img.height,
                "hash": f"{dhash(img):016x}",
                "layer01": raw_pic.get("content_layer"),
                "layer02": pic["content_layer"],
                "captions01": _ref_list(raw_pic.get("captions", [])),
                "captions02": _ref_list(pic["captions"]),
            }
        )

    texts = []
    for t in post["texts"]:
        if not t.get("prov"):
            continue
        prov = t["prov"][0]
        texts.append(
            {
                "ref": t["self_ref"],
                "label": t["label"],
                "page": prov["page_no"],
                "bbox": to_topleft(prov["bbox"], pages[prov["page_no"]][1]),
                "text": t.get("text", "")[:TEXT_MAX_CHARS],
            }
        )

    return {
        "version": CACHE_VERSION,
        "doc": stem,
        "pages": pages,
        "pictures": pictures,
        "texts": texts,
        "order": reading_order(post),
    }


def build_cache(data_dir: Path, cache_dir: Path, log=print) -> None:
    """Builds the cache for any document that is missing or out of date."""
    (cache_dir / "docs").mkdir(parents=True, exist_ok=True)
    stems = doc_stems(data_dir)
    for i, stem in enumerate(stems, 1):
        out = cache_dir / "docs" / f"{stem}.json"
        src = data_dir / "02_post_processed" / f"{stem}.json"
        if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
            try:
                if json.loads(out.read_text()).get("version") == CACHE_VERSION:
                    continue
            except json.JSONDecodeError:
                pass
        log(f"[cache] {i}/{len(stems)} {stem}")
        doc = build_doc(data_dir, stem, cache_dir / "thumbs" / stem)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, out)


def load_cached_doc(cache_dir: Path, stem: str) -> dict:
    return json.loads((cache_dir / "docs" / f"{stem}.json").read_text())
