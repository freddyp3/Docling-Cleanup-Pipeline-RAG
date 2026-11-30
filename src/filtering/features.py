"""Feature dump for figure filtering v1.

One row per picture in raw Docling (01_raw_docling), with its ground-truth label from
03_manual_refined/annotations ("" if the picture has no decision). Each row is one picture's
feature vector; the whole CSV is the feature matrix X plus the label column y.

Features are grouped by the category they were proposed for (CATEGORY_FEATURES); a feature
shared by several categories is computed once. The logo keyword columns come from the list in
03_manual_refined/logo_keywords.json (made in the review tool's Cover pages tab), one column
per keyword.

The thresholds below that define a feature (what counts as "near", "a possible logo", "white")
are starting values, to check on dev.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.benchmark.figures import load_ground_truth
from src.review_tool.cache import dhash, to_topleft

# --- definitions (starting values) ---
NEAR_FRAC = 0.10  # "near the picture": within 10% of the page height, in any direction
BOX_TOL = 0.02  # same box: every edge within 2% of the page width / height
HASH_BITS = 5  # same image: dHash at most 5 of 64 bits apart (the review tool's grouping threshold)
SMALL_PIC_AREA = 0.05  # a possible logo: another picture on the page, no caption, under 5% of the page
SIGNATURE_WHITE = 0.60  # a possible signature: another picture on the page that is at least 60% white
THUMB = 128  # image statistics are computed on a copy shrunk to at most 128 x 128 px
WHITE_LEVEL = 230  # a pixel is white if its grey level (0-255) is at least this
GREY_SPREAD = 24  # a pixel has no colour if its R, G and B differ by at most this
COLOUR_BITS = 4  # distinct colours are counted after keeping 4 bits per channel (16 levels)

NEAR_KEYWORDS = {"prepared by:", "prepared for:"}  # count only near the picture; the others anywhere on the page
SIGNOFF_KEYWORDS = {  # column suffix -> pattern; whole words, any case
    "signed": r"signed",
    "sealed": r"sealed",
    "p_geo": r"P\.\s?Geo\.?",
    "p_eng": r"P\.\s?Eng\.?",
    "qualified_person": r"Qualified Person",
    "dated": r"Dated",
    "certificate": r"certificate",
}
CREDENTIALS = r"P\.\s?Geo|P\.\s?Eng|Geo\.|M\.\s?Sc|Ph\.\s?D|B\.\s?Sc"  # "name with credentials" near the picture
SIGNOFF_HEADER = re.compile(r"signature|certificate|qualification|qualified person", re.I)
# A real figure caption, as in the review tool (static/app.js).
REAL_CAPTION = re.compile(
    r"^\s*(fig(ure|\.)?|figura|table|tableau|tab\.|exhibit|chart|graph|graphique|plate|map|carte|photo)\b", re.I
)
KEYWORDS = "kw_*"  # placeholder in CATEGORY_FEATURES for the per-keyword columns

# --- pair thresholds: each part's best single cutoff on dev, unrounded as in the analyze cuts CSVs
# ---
LOGO_PAGE_FRAC = 0.05747  # page_frac <= : near the start of the doc
LOGO_AREA = 0.078322  # area <= : small
LOGO_REPEAT_BOX = 0.0781  # repeat_box_share <= : doesn't repeat
OTHER_EDGE = 0.1476  # edge_dist >= : away from the top/bottom edge
OTHER_GREY = 0.9768  # grey_share >= : no colour
OTHER_AREA = 0.0446  # area <= : small
OTHER_REPEAT_HASH = 0.025  # repeat_hash_share <= : doesn't repeat
DECO_WIDTH = 0.467156  # width >= : wide
DECO_AREA = 0.148482  # area >= : big
DECO_PAGE_FRAC = 0.0277  # page_frac <= : near the start of the doc
DECO_REPEAT_BOX = 0.0  # repeat_box_share == : not in the same box on any other page
PAIR_DECIMALS = 4  # pair rules compare values rounded as in the CSV the cutoffs were measured on (e.g. 0.078125 -> 0.0781)


def whole_words(pattern: str) -> re.Pattern:
    """Matches the pattern only as whole words, any case: "dated" doesn't match inside "Updated"."""
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.I)


def keyword_columns(keywords: list[str]) -> dict[str, str]:
    """{column name: keyword}. "Prepared by:" and "Prepared for:" count near the picture: kw_near_<slug>."""
    out: dict[str, str] = {}
    for kw in keywords:
        slug = re.sub(r"\W+", "_", kw.lower()).strip("_") or "kw"
        name = f"kw_near_{slug}" if kw.strip().lower() in NEAR_KEYWORDS else f"kw_{slug}"
        base, i = name, 2
        while name in out:
            name, i = f"{base}_{i}", i + 1
        out[name] = kw
    return out


CATEGORY_FEATURES: dict[str, list[str]] = {
    "header_footer": [
        "x0", "y0", "x1", "y1", "x_center", "y_center", "edge_dist",
        "width", "height", "area", "aspect",
        "repeat_box_pages", "repeat_box_share", "repeat_hash_pages", "repeat_hash_share",
        "near_page_header_footer", "has_caption",
    ],
    "logo": [
        "on_page1", "page_frac", "y_center", "x_center",
        "width", "height", "area", "aspect",
        "repeat_hash_share", "repeat_box_share",
        "n_colours",
        "has_caption", "n_texts_page", "n_possible_logos", KEYWORDS, "page1_and_keyword",
        "pair_l1_early_norepeat", "pair_l2_small_nocap_norepeat", "pair_l4_early_small_nocap",
        "pair_l5_early_norepeat_small", "pair_l8_prepfor_small_norepeat",
    ],
    "other": [
        "page_frac", "edge_dist",
        "width", "height", "area", "aspect",
        "grey_share", "white_share",
        "repeat_hash_share", "n_possible_signatures",
        *[f"sig_{k}" for k in SIGNOFF_KEYWORDS], "caption_signoff", "near_credentials", "signoff_header", "n_texts_page",
        "pair_o1_body_grey", "pair_o5_creds_small", "pair_o6_grey_norepeat", "pair_o7_body_creds",
        "pair_o9_body_grey_small", "pair_o10_grey_signoff",
    ],
    "decorative": [
        "on_page1", "on_last_page", "page_frac",
        "width", "height", "area", "aspect",
        "n_colours",
        "repeat_hash_share", "repeat_box_share",
        "real_caption", "n_texts_page", "n_possible_logos", KEYWORDS,
        "pair_d1_page1_big", "pair_d2_page1_wide", "pair_d3_coverback_big", "pair_d4_coverback_wide",
        "pair_d7_big_norepeat_nocap", "pair_d8_early_wide_norepeat", "pair_d11_coverback_wide_norepeat",
    ],
}  # fmt: skip
ID_COLUMNS = ["doc", "ref", "page", "n_pages", "label"]


def category_features(category: str, keywords: list[str]) -> list[str]:
    cols = []
    for f in CATEGORY_FEATURES[category]:
        cols.extend(keyword_columns(keywords) if f == KEYWORDS else [f])
    return cols


def columns(keywords: list[str]) -> list[str]:
    """All CSV columns: the id columns, then every category's features, each feature once."""
    out = list(ID_COLUMNS)
    for cat in CATEGORY_FEATURES:
        out.extend(c for c in category_features(cat, keywords) if c not in out)
    return out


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

    def area_frac(self) -> float:
        x0, y0, x1, y1 = self.norm()
        return (x1 - x0) * (y1 - y0)


@dataclass
class Text:
    label: str
    box: Box
    text: str


@dataclass
class Pic:
    ref: str
    page: int
    box: Box
    hash: int | None
    has_caption: bool
    caption_text: str = ""
    n_colours: int = 0
    white_share: float = 0.0
    grey_share: float = 0.0


def _box(item: dict, doc: dict) -> tuple[int, Box]:
    prov = item["prov"][0]
    size = doc["pages"][str(prov["page_no"])]["size"]
    x0, y0, x1, y1 = to_topleft(prov["bbox"], size["height"])
    return prov["page_no"], Box(x0, y0, x1, y1, size["width"], size["height"])


def _on_white(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def image_stats(img: Image.Image) -> dict:
    """dHash, distinct colours, share of white pixels, share of pixels without colour."""
    rgb = _on_white(img)
    rgb.thumbnail((THUMB, THUMB), Image.Resampling.NEAREST)  # NEAREST: no new in-between colours
    a = np.asarray(rgb, dtype=np.int16)
    grey = np.asarray(rgb.convert("L"), dtype=np.int16)
    q = a >> (8 - COLOUR_BITS)
    codes = (q[..., 0] << (2 * COLOUR_BITS)) | (q[..., 1] << COLOUR_BITS) | q[..., 2]
    return {
        "hash": dhash(img),
        "n_colours": int(len(np.unique(codes))),
        "white_share": float((grey >= WHITE_LEVEL).mean()),
        "grey_share": float(((a.max(axis=2) - a.min(axis=2)) <= GREY_SPREAD).mean()),
    }


def _image(pic: dict) -> Image.Image | None:
    uri = (pic.get("image") or {}).get("uri", "")
    if not uri.startswith("data:"):
        return None
    img = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    img.load()
    return img


def load_pictures(doc: dict) -> list[Pic]:
    text_by_ref = {t["self_ref"]: t.get("text", "") for t in doc["texts"]}
    out = []
    for p in doc["pictures"]:
        if not p.get("prov"):
            continue
        page, box = _box(p, doc)
        caps = [c["$ref"] for c in p.get("captions", [])]
        pic = Pic(p["self_ref"], page, box, None, bool(caps), " ".join(text_by_ref.get(c, "") for c in caps))
        img = _image(p)
        if img is not None:
            s = image_stats(img)
            pic.hash, pic.n_colours, pic.white_share, pic.grey_share = s["hash"], s["n_colours"], s["white_share"], s["grey_share"]
        out.append(pic)
    return out


def load_texts(doc: dict) -> dict[int, list[Text]]:
    out: dict[int, list[Text]] = {}
    for t in doc["texts"]:
        if t.get("prov"):
            page, box = _box(t, doc)
            out.setdefault(page, []).append(Text(t.get("label", ""), box, t.get("text", "")))
    return out


def same_box(a: Box, b: Box) -> bool:
    return all(abs(u - v) <= BOX_TOL for u, v in zip(a.norm(), b.norm()))


def same_image(a: int | None, b: int | None) -> bool:
    return a is not None and b is not None and (a ^ b).bit_count() <= HASH_BITS


def is_near(pic: Pic, t: Text) -> bool:
    return pic.box.distance(t.box) <= NEAR_FRAC * pic.box.h


# --- features, by the category they were proposed for ---


def header_footer_features(pic: Pic, pics: list[Pic], texts: list[Text], n_pages: int) -> dict:
    x0, y0, x1, y1 = pic.box.norm()
    w, h = x1 - x0, y1 - y0
    # Repeats are counted in pages: two matches on the same page count once.
    others = [q for q in pics if q.page != pic.page]
    box_pages = {q.page for q in others if same_box(pic.box, q.box)}
    hash_pages = {q.page for q in others if same_image(pic.hash, q.hash)}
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
        "near_page_header_footer": int(any(t.label in ("page_header", "page_footer") and is_near(pic, t) for t in texts)),
        "has_caption": int(pic.has_caption),
    }


def page_features(pic: Pic, page_pics: list[Pic], texts: list[Text], n_pages: int) -> dict:
    """Shared by logo, other and decorative: where the page is, what else is on it, the image itself."""
    others = [q for q in page_pics if q is not pic]
    return {
        "on_page1": int(pic.page == 1),
        "on_last_page": int(pic.page == n_pages),
        "page_frac": pic.page / n_pages,
        "n_colours": pic.n_colours,
        "white_share": pic.white_share,
        "grey_share": pic.grey_share,
        "n_texts_page": len(texts),
        "n_possible_logos": sum(1 for q in others if not q.has_caption and q.box.area_frac() < SMALL_PIC_AREA),
        "n_possible_signatures": sum(1 for q in others if q.white_share >= SIGNATURE_WHITE),
    }


def keyword_features(pic: Pic, texts: list[Text], kw_cols: dict[str, str]) -> dict:
    """One column per logo keyword (1 if found); near-scope keywords only count near the picture."""
    out = {}
    for col, kw in kw_cols.items():
        rx = whole_words(re.escape(kw))
        scope = [t for t in texts if is_near(pic, t)] if col.startswith("kw_near_") else texts
        out[col] = int(any(rx.search(t.text) for t in scope))
    out["page1_and_keyword"] = int(pic.page == 1 and any(out.values()))
    return out


def other_features(pic: Pic, texts: list[Text]) -> dict:
    out = {}
    for name, pattern in SIGNOFF_KEYWORDS.items():
        rx = whole_words(pattern)
        out[f"sig_{name}"] = int(any(rx.search(t.text) for t in texts))
    any_signoff = whole_words("|".join(SIGNOFF_KEYWORDS.values()))
    out["caption_signoff"] = int(bool(any_signoff.search(pic.caption_text)))
    creds = whole_words(CREDENTIALS)
    out["near_credentials"] = int(any(is_near(pic, t) and creds.search(t.text) for t in texts))
    out["signoff_header"] = int(any(t.label == "section_header" and SIGNOFF_HEADER.search(t.text) for t in texts))
    return out


def decorative_features(pic: Pic) -> dict:
    return {"real_caption": int(bool(REAL_CAPTION.search(pic.caption_text)))}


def pair_features(row: dict) -> dict:
    """The chosen pairs as 0/1 columns, from the row's already-computed columns.

    Logistic regression adds features, it can't learn "A AND B"; these give it the ANDs.
    A missing keyword column (no "Prepared for" in the keyword list) counts as 0. Values are rounded to
    PAIR_DECIMALS first, as in the feature dump the thresholds were picked on.
    """
    r = {k: round(v, PAIR_DECIMALS) if isinstance(v, float) else v for k, v in row.items()}
    early, small, norepeat = r["page_frac"] <= LOGO_PAGE_FRAC, r["area"] <= LOGO_AREA, r["repeat_box_share"] <= LOGO_REPEAT_BOX
    nocap = r["has_caption"] == 0
    body, grey = r["edge_dist"] >= OTHER_EDGE, r["grey_share"] >= OTHER_GREY
    creds, o_small = bool(r["near_credentials"]), r["area"] <= OTHER_AREA
    coverback = bool(r["on_page1"] or r["on_last_page"])
    wide, big, d_norepeat = r["width"] >= DECO_WIDTH, r["area"] >= DECO_AREA, r["repeat_box_share"] == DECO_REPEAT_BOX
    pairs = {
        "pair_l1_early_norepeat": early and norepeat,
        "pair_l2_small_nocap_norepeat": small and nocap and norepeat,
        "pair_l4_early_small_nocap": early and small and nocap,
        "pair_l5_early_norepeat_small": early and norepeat and small,
        "pair_l8_prepfor_small_norepeat": bool(r.get("kw_prepared_for", 0)) and small and norepeat,
        "pair_o1_body_grey": body and grey,
        "pair_o5_creds_small": creds and o_small,
        "pair_o6_grey_norepeat": grey and r["repeat_hash_share"] <= OTHER_REPEAT_HASH,
        "pair_o7_body_creds": body and creds,
        "pair_o9_body_grey_small": body and grey and o_small,
        "pair_o10_grey_signoff": grey and bool(r["signoff_header"] or r["near_credentials"]),
        "pair_d1_page1_big": bool(r["on_page1"]) and big,
        "pair_d2_page1_wide": bool(r["on_page1"]) and wide,
        "pair_d3_coverback_big": coverback and big,
        "pair_d4_coverback_wide": coverback and wide,
        "pair_d7_big_norepeat_nocap": big and d_norepeat and r["real_caption"] == 0,
        "pair_d8_early_wide_norepeat": r["page_frac"] <= DECO_PAGE_FRAC and wide and d_norepeat,
        "pair_d11_coverback_wide_norepeat": coverback and wide and d_norepeat,
    }
    return {k: int(v) for k, v in pairs.items()}


def doc_rows(stem: str, doc: dict, labels: dict[str, str], keywords: list[str] | None = None) -> list[dict]:
    pics = load_pictures(doc)
    texts = load_texts(doc)
    n_pages = len(doc["pages"])
    kw_cols = keyword_columns(keywords or [])
    by_page: dict[int, list[Pic]] = {}
    for p in pics:
        by_page.setdefault(p.page, []).append(p)
    rows = []
    for pic in pics:
        page_texts = texts.get(pic.page, [])
        row = {"doc": stem, "ref": pic.ref, "page": pic.page, "n_pages": n_pages, "label": labels.get(pic.ref, "")}
        row.update(header_footer_features(pic, pics, page_texts, n_pages))
        row.update(page_features(pic, by_page[pic.page], page_texts, n_pages))
        row.update(keyword_features(pic, page_texts, kw_cols))
        row.update(other_features(pic, page_texts))
        row.update(decorative_features(pic))
        row.update(pair_features(row))
        rows.append(row)
    return rows


def load_keywords(data_dir: Path) -> list[str]:
    f = data_dir / "03_manual_refined" / "logo_keywords.json"
    return json.loads(f.read_text()).get("keywords", []) if f.exists() else []


def dump(data_dir: Path, docs: list[str], out: Path, log=print) -> Path:
    gt = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    keywords = load_keywords(data_dir)
    cols = columns(keywords)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for stem in docs:
            doc = json.loads((data_dir / "01_raw_docling" / f"{stem}.json").read_text())
            for row in doc_rows(stem, doc, gt.get(stem, {}), keywords):
                writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
                key = row["label"] or "(no decision)"
                counts[key] = counts.get(key, 0) + 1
            log(f"[features] {stem}")
    log(f"[features] {out}: {sum(counts.values())} pictures, {len(cols) - len(ID_COLUMNS)} features, "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))  # fmt: skip
    return out
