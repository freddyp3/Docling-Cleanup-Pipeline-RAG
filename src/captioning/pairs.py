"""Caption correction v2, step 1: pairs of a picture and a text block that could be its caption.

One row per pair on the same page, with things you can see on the page: how far apart they are, what is closest to
what, and the side this report puts its captions on. model.py turns a row into a probability.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from .assign import Box, Options, Pic, Unit, _pictures, _texts, find_candidates, fits, h_overlap, is_table_caption

if TYPE_CHECKING:
    from .pdf_text import PdfCaptions

FEATURES = {  # what the model uses
    "distance": "points between the picture and the block (log scale)",
    "nearest_block": "no other candidate is closer to this picture",
    "nearest_picture": "no other picture is closer to this block",
    "usual_side": "how many of the report's nearby captions are on this side of their picture (-1 none, 1 all)",
    "docling_link": "Docling already linked the two",
}
TESTED = {  # tried on dev and left out: they didn't help (docs/caption_correction.md)
    "below": "the block is below the picture",
    "lined_up": "how much of their width they share",
    "picture_between": "another picture is in between",
    "text_between": "other text or a table is in between",
    "figure_n": 'the block starts with "Figure N", "Photo N", ...',
    "caption_label": "Docling labelled the block a caption",
    "panel_letter": 'the block starts with a panel letter, "(a)"',
}

NEAR = 36.0  # half an inch in points: how close a heading must be to count as a chart title, and a caption to count as "usual side"
SIDE_PAGES = 10  # pages before and after that show the usual side
EDGE, SAME_PLACE, MIN_PAGES = 0.12, 6.0, 3  # running header / footer picture: share of the page height, points, pages
PANEL_RE = re.compile(r"^\s*\([a-z]\)\s*\w")  # "(a) View of ..."
SECTION_RE = re.compile(r"^\s*\d{1,2}(\.\d+)*\.?\s+\D")  # "14.6 Compositing"


def page_heights(doc: dict) -> dict[int, float]:
    return {int(k): v["size"]["height"] for k, v in doc.get("pages", {}).items()}


def pictures_in_play(doc: dict) -> list[Pic]:
    """Pictures that can get a caption. Not furniture, and not a running header / footer: same place at the page edge on 3+ pages."""
    heights = page_heights(doc)
    furniture = {p["self_ref"] for p in doc.get("pictures", []) if p.get("content_layer") == "furniture"}
    pics = [p for p in _pictures(doc) if p.ref not in furniture]

    def at_edge(p: Pic) -> bool:
        height = heights.get(p.page, 0.0)
        middle = (p.box.t + p.box.b) / 2
        return min(middle, height - middle) < EDGE * height

    def same_place(a: Box, b: Box) -> bool:
        return max(abs(a.l - b.l), abs(a.t - b.t), abs(a.r - b.r), abs(a.b - b.b)) < SAME_PLACE

    edge = [p for p in pics if at_edge(p)]
    running = {p.ref for p in edge if len({q.page for q in edge if same_place(p.box, q.box)}) >= MIN_PAGES}
    return [p for p in pics if p.ref not in running]


def candidates(doc: dict, pdf: PdfCaptions | None = None) -> list[Unit]:
    """v1's caption candidates without numbered section headings, plus "(a) ..." panel captions and "Table N" blocks that Docling
    linked to a picture. v1 already leaves out other "Table N" blocks, captions of tables, notes and running headers / footers.
    pdf: the captions that find_captions() added to doc. The blocks they stand for are left out."""
    pages_with = defaultdict(set)  # exact text -> its pages
    for _, t, page, _ in _texts(doc, page_heights(doc)):
        pages_with[t["text"]].add(page)

    def never(t: dict) -> bool:  # "14.6 Compositing", or a header / footer line that repeats and starts like a figure ("Exhibit 99.1")
        running = t["label"] in ("page_header", "page_footer") and len(pages_with[t["text"]]) >= MIN_PAGES
        return running or (t["label"] == "section_header" and bool(SECTION_RE.match(t["text"])))

    left_out = {t["self_ref"] for t in doc.get("texts", []) if never(t)}
    units = [u for u in find_candidates(doc, Options(title_gap=NEAR), Counter()) if u.refs[0] not in left_out]
    skip = {r for u in units for r in u.refs} | {c["$ref"] for t in doc.get("tables", []) for c in t.get("captions", [])}
    linked = {c["$ref"] for p in doc.get("pictures", []) for c in p.get("captions", [])}
    for _, t, page, box in _texts(doc, page_heights(doc)):
        panel = t["label"] in ("caption", "text", "list_item") and PANEL_RE.match(t["text"])
        if t["self_ref"] not in skip and (panel or (t["self_ref"] in linked and is_table_caption(t["text"]))):
            units.append(Unit([t["self_ref"]], page, box, False))
    if pdf is not None:
        units = [u for u in units if u.refs[0] not in pdf.damaged]
        known = {r: u for u in units for r in u.refs}
        for _, t, page, box in _texts(doc, page_heights(doc)):
            if t["self_ref"] in pdf.misread:
                if t["self_ref"] in known:
                    known[t["self_ref"]].sure = True
                else:
                    units.append(Unit([t["self_ref"]], page, box, True))
    return units


def usual_side(links: list[tuple], units: list[Unit], ui: int, side: str) -> float:
    """-1..1 from the other "Figure N" captions on nearby pages (all pages if there are none) that are close to exactly one picture.
    0 for a block that isn't "Figure N"; near 0 when there are few captions to go by."""
    if not units[ui].sure:
        return 0.0
    close: dict[int, list[str]] = defaultdict(list)
    for _, j, s, gap in links:
        if j != ui and units[j].sure and gap <= NEAR:
            close[j].append(s)
    votes = {j: s[0] for j, s in close.items() if len(s) == 1}
    nearby = [j for j in votes if abs(units[j].page - units[ui].page) <= SIDE_PAGES] or list(votes)
    same = sum(votes[j] == side for j in nearby)
    return (2 * same - len(nearby)) / (len(nearby) + 1)


def between(a: Box, b: Box, others: list[Box]) -> bool:
    """One of the other boxes is (mostly) in the space between a and b, one of which is above the other."""
    top, bottom = (a, b) if a.b >= b.b else (b, a)
    left, right = min(a.l, b.l), max(a.r, b.r)
    return any(min(x.t, top.b) - max(x.b, bottom.t) > (x.t - x.b) / 2 and x.r > left and x.l < right for x in others)


def doc_rows(name: str, doc: dict, pdf: PdfCaptions | None = None) -> list[dict]:
    """One row per pair where the block is above or below the picture: ids (doc, page, picture, refs), FEATURES and TESTED."""
    pics, units = pictures_in_play(doc), candidates(doc, pdf)
    texts = {t["self_ref"]: t for t in doc.get("texts", [])}
    linked = {p["self_ref"]: [c["$ref"] for c in p.get("captions", [])] for p in doc.get("pictures", [])}

    def allowed(p: Pic, u: Unit) -> bool:  # a picture of a table keeps the "Table N" caption Docling gave it; no other picture gets it
        return u.refs[0] in linked[p.ref] or not is_table_caption(texts[u.refs[0]]["text"])

    links = []  # (picture, number of the block, side, gap) for every block above or below a picture on its page
    for p in pics:
        for ui, u in enumerate(units):
            place = fits(p, u, Options(max_gap=math.inf))
            if place and allowed(p, u):
                links.append((p, ui, *place))
    nearest_to_pic, nearest_to_unit = defaultdict(lambda: math.inf), defaultdict(lambda: math.inf)
    for p, ui, _, gap in links:
        nearest_to_pic[p.ref] = min(nearest_to_pic[p.ref], gap)
        nearest_to_unit[ui] = min(nearest_to_unit[ui], gap)
    blocks = defaultdict(list)  # page -> (ref, box) of every text block and table
    for _, t, page, box in _texts({"texts": [*doc.get("texts", []), *doc.get("tables", [])]}, page_heights(doc)):
        blocks[page].append((t["self_ref"], box))
    rows = []
    for p, ui, side, gap in links:
        u, first = units[ui], texts[units[ui].refs[0]]
        rows.append({
            "doc": name, "page": p.page, "picture": p.ref, "refs": " ".join(u.refs),
            "distance": math.log1p(max(0.0, gap)),
            "nearest_block": int(gap <= nearest_to_pic[p.ref]),
            "nearest_picture": int(gap <= nearest_to_unit[ui]),
            "usual_side": usual_side(links, units, ui, side),
            "docling_link": int(u.refs[0] in linked[p.ref]),
            "below": int(side == "below"),
            "lined_up": h_overlap(p.box, u.box),
            "picture_between": int(between(p.box, u.box, [q.box for q in pics if q.page == p.page and q.ref != p.ref])),
            "text_between": int(between(p.box, u.box, [b for r, b in blocks[p.page] if r not in u.refs])),
            "figure_n": int(u.sure),
            "caption_label": int(first["label"] == "caption"),
            "panel_letter": int(bool(PANEL_RE.match(first["text"]))),
        })
    return rows
