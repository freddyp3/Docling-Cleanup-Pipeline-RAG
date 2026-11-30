"""Caption correction v1: re-assign `pictures[*].captions` in a DoclingDocument.

Steps (most can be switched off through `Options`, for the ablation):

1. Candidates: text blocks that start like a figure caption ("Figure 7-1 ...", "FIG. 3", "Photo 1:"),
   blocks labelled `caption`, and short `section_header` blocks (chart titles in a grid; these only
   fit within `title_gap`). Left out: blocks linked to a table in the input, "Table N" blocks,
   body-text mentions ("In Figure 7-7, ...", "Figure 16-19 summarizes ..."), `caption` blocks that
   are notes ("Source: ...", "A) ...") and running headers/footers (same text on 3+ pages).
2. Two-block captions: a block that is only "Figure N" is joined with the block right below it or
   to its right on the same line.
3. Proximity: a candidate fits a picture when it is on the same page, overlaps it horizontally and
   sits directly above or below it within `max_gap` points. Note/source blocks in between don't count
   in the gap. The side the document uses on nearby pages (voted by "Figure N" captions that fit only
   one picture) is preferred: a "Figure N" caption on the other side costs `side_penalty` more.
4. Assignment: sure pairs first ("Figure N", small gap, preferred side, fits only this picture), then
   the rest by matching: as many pairs as possible, then the smallest total gap. Each caption goes to
   one picture.
5. Group captions: a caption right above or below a row or grid of pictures is shared with the
   pictures of the group that got no caption of their own.
6. Fallback: a picture with no candidate keeps its input caption, unless that block is a running
   header/footer (or, as options, keeps it always / gets none).

The output is a copy of the input with only `pictures[*].captions` and the `parent` of text blocks
changed. Text IDs and text content are never touched; no blocks are added.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import dataclass, field

# ---------- patterns ----------

FIG_WORD = r"(?:figure|figures|fig\.?|figs\.?|photo|photos|photograph|plate|map|chart|graph|exhibit)"
NUMBER = r"(?:[A-Z]-?)?\d+(?:[.\-–]\d+)*[a-z]?"
FIG_RE = re.compile(rf"^\s*{FIG_WORD}\s*{NUMBER}", re.I)
# a block that is only the label, e.g. "FIGURE 8.1", "Photo 2:", "Figure 3 -"
FIG_ONLY_RE = re.compile(rf"^\s*{FIG_WORD}\s*{NUMBER}\s*[:.\-–]?\s*$", re.I)
TABLE_RE = re.compile(rf"^\s*tables?\s*{NUMBER}", re.I)
MENTION_PREFIX_RE = re.compile(
    rf"^\s*(?:in|on|see|as\s+shown\s+(?:in|on)|shown\s+in|refer\s+to|from|per)\s+(?:the\s+)?{FIG_WORD}\s*\d", re.I
)
# words that follow the figure number in running text ("Figure 16-19 summarizes ...")
MENTION_VERBS = {
    "shows", "show", "showing", "summarizes", "summarises", "summarize", "presents", "present", "illustrates",
    "illustrate", "displays", "display", "depicts", "depict", "is", "are", "was", "were", "provides", "outlines",
    "highlights", "indicates", "contains", "gives", "compares", "demonstrates", "lists", "plots", "also", "and",
    "below", "above", "details", "describes", "represents", "has", "have", "includes", "to", "through", "for",
}

CAPTION_LABEL = "caption"
# blocks that sit between a picture and its caption: notes, sources, sub-figure keys
NOTE_RE = re.compile(r"^\s*(?:\(?\s*(?:notes?|sources?|modified|after|adapted|data|credit|scale|legend)\b|\(|[A-Za-z]\)\s)", re.I)
NOTE_LABELS = {"text", "caption", "footnote", "list_item"}


def repeat_key(text: str) -> str:
    """Text with digits dropped, to find running headers/footers ("Page 151 of 187")."""
    return re.sub(r"[\d\s]+", " ", text).strip().lower()


STOPWORDS = {"and", "or", "of", "the", "by", "for", "to", "in", "on", "at", "a", "an", "with", "from"}


def is_title_text(text: str, opt: "Options") -> bool:
    """A short block that can be a chart title: not a label ending in ':' ("Report Prepared for:"),
    not made only of stopwords ("and")."""
    words = re.findall(r"[A-Za-z]+", text.lower())
    if opt.title_reject_colon and text.rstrip().endswith(":"):
        return False
    if opt.title_reject_stopwords and all(w in STOPWORDS for w in words):
        return False
    return True


def is_figure_pattern(text: str) -> bool:
    return bool(FIG_RE.match(text))


def is_table_caption(text: str) -> bool:
    return bool(TABLE_RE.match(text))


def is_body_mention(text: str) -> bool:
    """Running text that mentions a figure, rather than the figure's caption."""
    if MENTION_PREFIX_RE.match(text):
        return True
    m = FIG_RE.match(text)
    if not m:
        return False
    rest = text[m.end():]
    if re.match(r"^\s*[,;)]", rest):  # "Figure 7-7, the ..." / "Figure 3) ..."
        return True
    w = re.match(r"^\s+([a-z]+)\b", rest)  # lowercase word right after the number, no separator
    return bool(w and w.group(1) in MENTION_VERBS)


# ---------- geometry ----------


@dataclass(frozen=True)
class Box:
    """Bounding box in BOTTOMLEFT coordinates (t > b)."""

    l: float
    t: float
    r: float
    b: float

    def union(self, o: Box) -> Box:
        return Box(min(self.l, o.l), max(self.t, o.t), max(self.r, o.r), min(self.b, o.b))

    @property
    def width(self) -> float:
        return max(0.0, self.r - self.l)


def h_overlap(a: Box, b: Box) -> float:
    """Horizontal overlap as a share of the narrower box (0..1)."""
    ov = min(a.r, b.r) - max(a.l, b.l)
    return max(0.0, ov) / max(1e-6, min(a.width, b.width))


def v_overlap(a: Box, b: Box) -> float:
    ov = min(a.t, b.t) - max(a.b, b.b)
    return max(0.0, ov) / max(1e-6, min(a.t - a.b, b.t - b.b))


def side_gap(pic: Box, cap: Box) -> tuple[str, float]:
    """('below' | 'above', vertical gap in points; negative if they overlap)."""
    below = pic.b - cap.t
    above = cap.b - pic.t
    return ("below", below) if below >= above else ("above", above)


def item_box(item: dict, page_heights: dict[int, float]) -> tuple[int, Box] | None:
    prov = item.get("prov") or []
    if not prov:
        return None
    p = prov[0]
    bb = p["bbox"]
    if bb.get("coord_origin", "BOTTOMLEFT") == "TOPLEFT":
        h = page_heights.get(p["page_no"], 0.0)
        return p["page_no"], Box(bb["l"], h - bb["t"], bb["r"], h - bb["b"])
    return p["page_no"], Box(bb["l"], bb["t"], bb["r"], bb["b"])


# ---------- options ----------


@dataclass
class Options:
    max_gap: float = 36.0  # max vertical gap between picture and caption (pt)
    sure_gap: float = 14.0  # gap of a sure pair (pt)
    min_overlap: float = 0.3  # horizontal overlap, share of the narrower box
    overlap_tol: float = 6.0  # caption may overlap the picture box by this much (pt)
    cross_page: bool = False  # caption at the end of a page for the picture at the top of the next page (and mirror)
    cross_page_cost: float = 30.0
    side_votes: str = "unique"  # which pairs vote for the preferred side: "sure" or "unique" (see preferred_sides)
    side_penalty: float = 30.0  # added to the gap of a pair on the document's non-preferred side
    side_window: int = 10  # pages on each side used to find the local caption side
    join_gap: float = 16.0  # max gap between "Figure N" and the block below it (pt)
    join_line_gap: float = 40.0  # max gap between "Figure N" and the block to its right on the same line (pt)
    short_titles: bool = True  # a short section_header right next to a picture (chart title in a grid) is a candidate
    title_max_words: int = 8
    title_gap: float = 10.0
    title_reject_colon: bool = True  # "Report Prepared for:" is a label, not a title
    title_reject_stopwords: bool = True  # "and"
    title_skip_first_page: bool = False  # cover page
    reject_repeated: bool = True  # a `caption` block whose text (digits aside) is on 3+ pages is a header/footer
    notes_not_captions: bool = True  # a `caption` block that starts like a note ("Source:", "A) ...") is not a candidate
    skip_notes: bool = True  # "Notes:", "Source:", "A) ..." blocks between picture and caption don't count in the gap
    side_pref_all: bool = False  # apply the side penalty to label-only candidates too (not just "Figure N")
    group_gap: float = 24.0  # max gap between pictures of one row/grid (pt)
    sure_unique: bool = True  # a sure pair's caption fits no other picture
    assignment: str = "matching"  # "matching": most pairs, then least gap; "greedy": nearest pair first
    body_filter: bool = True
    side_pref: bool = True
    sure_first: bool = True
    share_groups: bool = True
    join_two_block: bool = True
    # picture with no candidate: "keep" its input caption unless that block is a running header/footer,
    # "keep_all" its input caption, or "none"
    fallback: str = "keep"
    exclude_tables: bool = True
    identity: bool = False  # write the input captions back unchanged (round-trip check)


# ---------- method ----------


@dataclass
class Unit:
    """A caption candidate: one block, or a "Figure N" block joined with the block after it."""

    refs: list[str]
    page: int
    box: Box
    sure: bool  # starts with a figure pattern (not only a `caption` label)
    max_gap: float | None = None  # tighter gap limit (short titles)


@dataclass
class Pic:
    ref: str
    page: int
    box: Box


@dataclass
class Result:
    captions: dict[str, list[str]]  # picture ref -> caption refs
    stats: Counter = field(default_factory=Counter)


def _texts(doc: dict, heights: dict[int, float]) -> list[tuple[int, dict, int, Box]]:
    out = []
    for i, t in enumerate(doc.get("texts", [])):
        pb = item_box(t, heights)
        if pb:
            out.append((i, t, pb[0], pb[1]))
    return out


def find_notes(doc: dict, units: list[Unit]) -> dict[int, list[Box]]:
    """Note/source blocks per page (not caption candidates)."""
    heights = {int(k): v["size"]["height"] for k, v in doc.get("pages", {}).items()}
    in_units = {r for u in units for r in u.refs}
    out: dict[int, list[Box]] = {}
    for _, t, page, box in _texts(doc, heights):
        if t["self_ref"] in in_units or t["label"] not in NOTE_LABELS or not NOTE_RE.match(t.get("text", "")):
            continue
        out.setdefault(page, []).append(box)
    return out


def find_candidates(doc: dict, opt: Options, stats: Counter, rejected: set[str] | None = None) -> list[Unit]:
    """Caption candidates of the doc. Refs of running headers/footers go into `rejected`."""
    rejected = set() if rejected is None else rejected
    heights = {int(k): v["size"]["height"] for k, v in doc.get("pages", {}).items()}
    table_linked = {c["$ref"] for tb in doc.get("tables", []) for c in tb.get("captions", [])}
    texts = _texts(doc, heights)

    def kind(t: dict) -> str | None:
        text = t.get("text", "")
        if opt.exclude_tables and (t["self_ref"] in table_linked or is_table_caption(text)):
            stats["cand_rejected_table"] += 1 if (is_figure_pattern(text) or t["label"] == CAPTION_LABEL) else 0
            return None
        pattern = is_figure_pattern(text)
        title = (
            opt.short_titles and not pattern and t["label"] == "section_header"
            and len(text.split()) <= opt.title_max_words and repeat_key(text) not in repeated
            and is_title_text(text, opt) and not (opt.title_skip_first_page and pages[t["self_ref"]] == 1)
        )
        if title:
            stats["cand_short_titles"] += 1
            return "title"
        if not pattern and t["label"] != CAPTION_LABEL:
            return None
        if opt.body_filter and is_body_mention(text):
            stats["cand_rejected_body_text"] += 1
            return None
        if not pattern and opt.reject_repeated and repeat_key(text) in repeated:
            stats["cand_rejected_repeated"] += 1
            rejected.add(t["self_ref"])
            return None
        if not pattern and opt.notes_not_captions and NOTE_RE.match(text):
            stats["cand_rejected_note"] += 1
            return None
        return "pattern" if pattern else "label"

    pages_of: dict[str, set[int]] = {}
    for _, t, page, _ in texts:
        pages_of.setdefault(repeat_key(t.get("text", "")), set()).add(page)
    repeated = {k for k, v in pages_of.items() if k and len(v) >= 3}
    pages = {t["self_ref"]: page for _, t, page, _ in texts}
    kinds = {i: kind(t) for i, t, _, _ in texts}
    units: list[Unit] = []
    used: set[int] = set()
    for n, (i, t, page, box) in enumerate(texts):
        k = kinds[i]
        if k is None or i in used:
            continue
        if opt.join_two_block and k == "pattern" and FIG_ONLY_RE.match(t.get("text", "")):
            partner = _join_partner(texts, n, page, box, opt, kinds)
            if partner is not None:
                j, tj, _, bj = texts[partner]
                used.add(j)
                units.append(Unit([t["self_ref"], tj["self_ref"]], page, box.union(bj), True))
                stats["joined_two_block"] += 1
                continue
        units.append(Unit([t["self_ref"]], page, box, k == "pattern", opt.title_gap if k == "title" else None))
    stats["candidates"] += len(units)
    return units


def _join_partner(texts, n: int, page: int, box: Box, opt: Options, kinds: dict) -> int | None:
    """Index (into texts) of the block right after a "Figure N" block: below it, or to its right on
    the same line, within join_gap. Must not be a figure/table caption itself."""
    best, best_d = None, None
    for m, (j, tj, pj, bj) in enumerate(texts):
        if m == n or pj != page:
            continue
        txt = tj.get("text", "")
        if is_figure_pattern(txt) or is_table_caption(txt):
            continue
        if v_overlap(box, bj) > 0.5 and bj.l >= box.r - 2:  # same line, to the right
            d = bj.l - box.r
        elif h_overlap(box, bj) > 0 and bj.t <= box.b + 2:  # below
            d = box.b - bj.t
        else:
            continue
        if d <= (opt.join_line_gap if bj.l >= box.r - 2 and v_overlap(box, bj) > 0.5 else opt.join_gap) and (
            best_d is None or d < best_d
        ):
            best, best_d = m, d
    return best


def _pictures(doc: dict) -> list[Pic]:
    heights = {int(k): v["size"]["height"] for k, v in doc.get("pages", {}).items()}
    out = []
    for p in doc.get("pictures", []):
        pb = item_box(p, heights)
        if pb:
            out.append(Pic(p["self_ref"], pb[0], pb[1]))
    return out


def fits(pic: Pic, u: Unit, opt: Options, notes: dict[int, list[Box]] | None = None) -> tuple[str, float] | None:
    if pic.page != u.page or h_overlap(pic.box, u.box) < opt.min_overlap:
        return None
    side, gap = side_gap(pic.box, u.box)
    if notes and gap > 0:
        lo, hi = (u.box.t, pic.box.b) if side == "below" else (pic.box.t, u.box.b)
        for nb in notes.get(pic.page, []):
            if nb.b >= lo - 2 and nb.t <= hi + 2 and h_overlap(nb, pic.box) > 0:
                gap -= nb.t - nb.b
    if gap < -opt.overlap_tol or gap > (u.max_gap if u.max_gap is not None else opt.max_gap):
        return None
    return side, gap


def preferred_sides(pairs, pics: dict[str, Pic], units: list[Unit], opt: Options) -> dict[int, str | None]:
    """Preferred caption side per page, from the sure pairs on pages within side_window.
    side_votes "sure": "Figure N" pairs with a small gap; "unique": "Figure N" captions that fit only one picture."""
    if opt.side_votes == "unique":
        n_fit = Counter(ui for _, ui, _, _ in pairs)
        sure = [(pics[p].page, side) for p, ui, side, gap in pairs if units[ui].sure and n_fit[ui] == 1]
    else:
        sure = [(pics[p].page, side) for p, ui, side, gap in pairs if units[ui].sure and gap <= opt.sure_gap]
    pages = {p.page for p in pics.values()}
    out: dict[int, str | None] = {}
    for pg in pages:
        c = Counter(s for q, s in sure if abs(q - pg) <= opt.side_window)
        if not c:
            c = Counter(s for _, s in sure)
        a, b = c["above"], c["below"]
        out[pg] = "above" if a > 2 * b else "below" if b > 2 * a else None
    return out


def cross_page_pairs(doc: dict, pics: dict[str, Pic], units: list[Unit], opt: Options) -> list[tuple]:
    """A "Figure N" caption that is the last body block of its page goes with the first picture of the
    next page when nothing comes before that picture ("page_before"), and the mirror case: a caption that
    is the first body block of a page goes with the last picture of the page before ("page_after")."""
    heights = {int(k): v["size"]["height"] for k, v in doc.get("pages", {}).items()}
    unit_refs = {r for u in units for r in u.refs}
    body: dict[int, list[Box]] = {}  # body text blocks that aren't caption candidates
    for _, t, page, box in _texts(doc, heights):
        if t.get("content_layer", "body") == "body" and t["label"] not in ("page_header", "page_footer") and t["self_ref"] not in unit_refs:
            body.setdefault(page, []).append(box)
    by_page: dict[int, list[Pic]] = {}
    for p in pics.values():
        by_page.setdefault(p.page, []).append(p)
    out = []
    for ui, u in enumerate(units):
        if not u.sure:
            continue
        page_pics = by_page.get(u.page, [])
        nothing_below = all(b.t > u.box.b for b in body.get(u.page, [])) and all(p.box.t > u.box.b for p in page_pics)
        nothing_above = all(b.b < u.box.t for b in body.get(u.page, [])) and all(p.box.b < u.box.t for p in page_pics)
        if nothing_below and by_page.get(u.page + 1):
            first = max(by_page[u.page + 1], key=lambda p: p.box.t)
            if all(b.t < first.box.t for b in body.get(u.page + 1, [])):
                out.append((first.ref, ui, "page_before", 0.0))
        if nothing_above and by_page.get(u.page - 1):
            last = min(by_page[u.page - 1], key=lambda p: p.box.b)
            if all(b.b > last.box.b for b in body.get(u.page - 1, [])):
                out.append((last.ref, ui, "page_after", 0.0))
    return out


def assign(doc: dict, opt: Options | None = None) -> Result:
    opt = opt or Options()
    stats: Counter = Counter()
    pic_list = [p for p in doc.get("pictures", [])]
    input_caps = {p["self_ref"]: [c["$ref"] for c in p.get("captions", [])] for p in pic_list}
    if opt.identity:
        stats["pictures"] += len(pic_list)
        stats["with_caption"] += sum(bool(v) for v in input_caps.values())
        return Result(input_caps, stats)

    rejected: set[str] = set()
    units = find_candidates(doc, opt, stats, rejected)
    pics = {p.ref: p for p in _pictures(doc)}
    notes = find_notes(doc, units) if opt.skip_notes else None
    pairs = []  # (pic ref, unit index, side, gap)
    for pr, pic in pics.items():
        for ui, u in enumerate(units):
            f = fits(pic, u, opt, notes)
            if f:
                pairs.append((pr, ui, f[0], f[1]))

    pref = preferred_sides(pairs, pics, units, opt) if opt.side_pref else {}
    same_page = list(pairs)
    if opt.cross_page:
        pairs += cross_page_pairs(doc, pics, units, opt)

    def cost(pair) -> float:
        pr, ui, side, gap = pair
        if side.startswith("page_"):
            return opt.cross_page_cost
        want = pref.get(pics[pr].page) if (units[ui].sure or opt.side_pref_all) else None
        return max(gap, 0.0) + (opt.side_penalty if want and side != want else 0.0)

    taken_pic: dict[str, int] = {}
    taken_unit: set[int] = set()

    def greedy(cands, rule: str) -> None:
        for pr, ui, side, gap in sorted(cands, key=lambda q: (cost(q), q[3])):
            if pr in taken_pic or ui in taken_unit:
                continue
            taken_pic[pr] = ui
            taken_unit.add(ui)
            stats[rule] += 1

    if opt.sure_first:
        n_fit = Counter(ui for _, ui, _, _ in same_page)
        sure = [
            q for q in same_page
            if units[q[1]].sure and q[3] <= opt.sure_gap
            and (not opt.sure_unique or n_fit[q[1]] == 1)
            and (not pref.get(pics[q[0]].page) or q[2] == pref[pics[q[0]].page])
        ]
        greedy(sure, "assigned_sure")
    rest = [q for q in pairs if q[0] not in taken_pic and q[1] not in taken_unit]
    if opt.assignment == "matching":
        _match(rest, cost, taken_pic, taken_unit, stats)
    else:
        greedy(rest, "assigned_proximity")

    captions: dict[str, list[str]] = {}
    for pr, ui in taken_pic.items():
        captions[pr] = list(units[ui].refs)

    if opt.share_groups:
        _share_group_captions(pics, units, taken_pic, captions, opt, stats)

    used_refs = {r for refs in captions.values() for r in refs}
    for p in pic_list:
        pr = p["self_ref"]
        if pr in captions:
            continue
        if opt.fallback in ("keep", "keep_all"):
            kept = [r for r in input_caps[pr] if r not in used_refs]
            if opt.fallback == "keep":
                kept = [r for r in kept if r not in rejected]
            captions[pr] = kept
            stats["fallback_kept_input"] += bool(kept)
        else:
            captions[pr] = []
    for p in pic_list:
        pr = p["self_ref"]
        stats["pictures"] += 1
        stats["with_caption"] += bool(captions[pr])
        stats["changed_vs_input"] += captions[pr] != input_caps[pr]
    return Result(captions, stats)


def _match(pairs, cost, taken_pic: dict, taken_unit: set, stats: Counter) -> None:
    """Most pairs first, then the smallest total cost (Hungarian method on the fitting pairs)."""
    if not pairs:
        return
    from scipy.optimize import linear_sum_assignment

    prs = sorted({q[0] for q in pairs})
    uis = sorted({q[1] for q in pairs})
    pi, ui_ = {r: i for i, r in enumerate(prs)}, {u: i for i, u in enumerate(uis)}
    big = 1e6
    m = [[0.0] * len(uis) for _ in prs]
    best: dict[tuple, float] = {}
    for q in pairs:
        c = cost(q) - big
        k = (pi[q[0]], ui_[q[1]])
        if c < best.get(k, 0.0):
            best[k] = c
            m[k[0]][k[1]] = c
    rows, cols = linear_sum_assignment(m)
    for r, c in zip(rows, cols):
        if (r, c) in best:
            taken_pic[prs[r]] = uis[c]
            taken_unit.add(uis[c])
            stats["assigned_proximity"] += 1


def _share_group_captions(pics, units, taken_pic, captions, opt: Options, stats: Counter) -> None:
    """Pictures close together on a page form a group (row or grid). A caption assigned to one
    picture of the group that sits right above or below the whole group is shared with the group's
    pictures that got no caption."""
    by_page: dict[int, list[Pic]] = {}
    for p in pics.values():
        by_page.setdefault(p.page, []).append(p)
    for page_pics in by_page.values():
        if len(page_pics) < 2:
            continue
        # connected components of "close" pictures
        parent = {p.ref: p.ref for p in page_pics}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, a in enumerate(page_pics):
            for b in page_pics[i + 1:]:
                same_row = v_overlap(a.box, b.box) > 0.5 and _h_gap(a.box, b.box) <= opt.group_gap
                same_col = h_overlap(a.box, b.box) > 0.5 and _v_gap(a.box, b.box) <= opt.group_gap
                if same_row or same_col:
                    parent[find(a.ref)] = find(b.ref)
        groups: dict[str, list[Pic]] = {}
        for p in page_pics:
            groups.setdefault(find(p.ref), []).append(p)
        for g in groups.values():
            if len(g) < 2:
                continue
            gbox = g[0].box
            for p in g[1:]:
                gbox = gbox.union(p.box)
            gpic = Pic("group", g[0].page, gbox)
            shared = None
            for p in g:
                ui = taken_pic.get(p.ref)
                if ui is not None and fits(gpic, units[ui], opt) and h_overlap(gbox, units[ui].box) > 0:
                    # the caption must sit outside the whole group, not between its rows
                    side, _ = side_gap(gbox, units[ui].box)
                    if (side == "below" and units[ui].box.t <= gbox.b + opt.overlap_tol) or (
                        side == "above" and units[ui].box.b >= gbox.t - opt.overlap_tol
                    ):
                        shared = ui
                        break
            if shared is None:
                continue
            for p in g:
                if p.ref not in captions:
                    captions[p.ref] = list(units[shared].refs)
                    stats["shared_group_caption"] += 1


def _h_gap(a: Box, b: Box) -> float:
    return max(a.l, b.l) - min(a.r, b.r)


def _v_gap(a: Box, b: Box) -> float:
    return max(a.b, b.b) - min(a.t, b.t)


# ---------- output ----------


TREE_KEYS = ("groups", "texts", "pictures", "tables", "key_value_items", "form_items")


def _nodes(doc: dict) -> dict[str, dict]:
    """Every node of the document tree by self_ref."""
    out = {doc[k]["self_ref"]: doc[k] for k in ("body", "furniture") if isinstance(doc.get(k), dict)}
    for k in TREE_KEYS:
        for n in doc.get(k, []):
            out[n["self_ref"]] = n
    return out


def _remove_child(node: dict | None, ref: str) -> None:
    if node is not None:
        node["children"] = [c for c in node.get("children", []) if c.get("$ref") != ref]


def apply_captions(doc: dict, captions: dict[str, list[str]]) -> dict:
    """Copy of doc with pictures[*].captions set from `captions` (pictures not in it keep theirs), and
    the tree kept consistent:
    - a newly linked caption moves from its old container's `children` to the picture's `children`
      and gets the picture as `parent` (a caption shared by several pictures: the first one, or the one
      it was already under);
    - a former caption that is no longer linked moves out of the picture's `children` into the
      picture's own parent container, right after the picture, and gets that container as `parent`.
    Nothing else changes."""
    out = copy.deepcopy(doc)
    nodes = _nodes(out)
    input_caps = {p["self_ref"]: [c["$ref"] for c in p.get("captions", [])] for p in out.get("pictures", [])}
    owners: dict[str, list[str]] = {}
    for p in out.get("pictures", []):
        refs = captions.get(p["self_ref"], input_caps[p["self_ref"]])
        p["captions"] = [{"$ref": r} for r in refs]
        for r in refs:
            owners.setdefault(r, []).append(p["self_ref"])

    # unlink: former captions that are under their picture but no longer linked anywhere
    for p in out.get("pictures", []):
        container = nodes.get(p.get("parent", {}).get("$ref"))
        insert_after = p["self_ref"]
        for r in input_caps[p["self_ref"]]:
            t = nodes.get(r)
            if r in owners or t is None or t.get("parent", {}).get("$ref") != p["self_ref"]:
                continue
            _remove_child(p, r)
            if container is not None:
                kids = container.setdefault("children", [])
                idx = next((i for i, c in enumerate(kids) if c.get("$ref") == insert_after), len(kids) - 1)
                kids.insert(idx + 1, {"$ref": r})
                t["parent"] = {"$ref": container["self_ref"]}
                insert_after = r

    # link: move each linked caption under its picture
    for r, own in owners.items():
        t = nodes.get(r)
        if t is None:
            continue
        old = t.get("parent", {}).get("$ref")
        target = old if old in own else own[0]
        if old == target:
            continue
        _remove_child(nodes.get(old), r)
        nodes[target].setdefault("children", []).append({"$ref": r})
        t["parent"] = {"$ref": target}
    return out


def tree_problems(doc: dict) -> list[str]:
    """Texts whose parent doesn't list them as a child, or that are listed as a child of a node that
    isn't their parent (or of several nodes)."""
    nodes = _nodes(doc)
    listed: dict[str, list[str]] = {}
    for ref, n in nodes.items():
        for c in n.get("children", []):
            listed.setdefault(c.get("$ref"), []).append(ref)
    probs = []
    for t in doc.get("texts", []):
        r, par = t["self_ref"], t.get("parent", {}).get("$ref")
        if listed.get(r, []) != [par]:
            probs.append(f"{r}: parent {par}, listed under {listed.get(r, [])}")
    return probs


def correct(doc: dict, opt: Options | None = None) -> tuple[dict, Result]:
    res = assign(doc, opt)
    return apply_captions(doc, res.captions), res
