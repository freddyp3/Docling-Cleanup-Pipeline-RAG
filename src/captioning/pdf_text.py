"""Caption correction: "Figure N" captions from the PDF's own text, for those that Docling didn't read well.

Docling reads some pages as an image. Then a caption can be missing, cut off, glued to the next one, or full of wrong letters,
although the PDF holds its exact text. pdftotext (poppler) gives that text with its place on the page.

find_captions() adds these captions to a copy of the document as ordinary text blocks, so that everything after it (candidates,
model, cascade) treats them like Docling's own. drop_unused() takes out those that no picture uses. Docling's blocks are never
changed or removed, and a caption that it read well, or with only a few wrong letters, keeps Docling's block.
"""

from __future__ import annotations

import html
import logging
import re
import subprocess
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

from .assign import FIG_ONLY_RE, NOTE_RE, Box, _texts, h_overlap, is_body_mention, is_figure_pattern, is_table_caption
from .pairs import MIN_PAGES, candidates, page_heights

TIMEOUT_S = 120
SIMILAR = 0.8  # share of equal letters from which Docling's block is good enough
CUT_OFF = 3  # letters that are missing at the end of a block that was cut off
LONGER = 1.3  # a block this much longer than the captions in it is a paragraph, not a damaged caption
LINE_GAP = 0.9  # between two lines of a caption, in line heights
SAME_LINE = 40.0  # points between two parts of one line
MAX_CHARS = 700

TAG_RE = re.compile(r"<(page|line|word)\b([^>]*)>(?:([^<]*)</word>)?")
NUMBER_RE = re.compile(r'(\w+)="([-\d.]+)"')
PLAIN = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "\u2010": "-", "\u2011": "-", "\u00ad": "-", "\u00a0": " "})

log = logging.getLogger(__name__)


class Line(NamedTuple):
    text: str
    box: Box  # as in a Docling document: from the bottom left corner


@dataclass
class PdfPage:
    width: float
    height: float
    lines: list[Line] = field(default_factory=list)


@dataclass
class PdfCaptions:
    doc: dict  # the document with the captions from the PDF as text blocks at the end
    first: int  # number of the first of them
    damaged: set[str] = field(default_factory=set)  # Docling's blocks that one of them stands for: no candidates any more
    misread: set[str] = field(default_factory=set)  # Docling's blocks that are "Figure N" captions with a wrong letter ("rigure 9-4")

    def added(self, ref: str) -> bool:
        return ref.startswith("#/texts/") and int(ref.rsplit("/", 1)[1]) >= self.first


# ---------- the PDF ----------


def read_pages(pdf: Path) -> list[PdfPage]:
    """The text lines of every page. Empty if pdftotext is missing or can't read the file: then only Docling's text is used."""
    try:
        run = subprocess.run(["pdftotext", "-bbox-layout", str(pdf), "-"], capture_output=True, check=True, timeout=TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("no text from the PDF (%s)", type(error).__name__)  # not the error itself: it holds the path
        return []
    return parse_pages(run.stdout.decode("utf-8", errors="replace"))


def parse_pages(xml: str) -> list[PdfPage]:
    pages: list[PdfPage] = []
    words: list[str] = []
    box: Box | None = None

    def end_line() -> None:
        if box is not None and (text := " ".join(words)):
            pages[-1].lines.append(Line(text, box))
        words.clear()

    for tag in TAG_RE.finditer(xml):
        at = {name: float(value) for name, value in NUMBER_RE.findall(tag[2])}
        if tag[1] == "word":
            if word := html.unescape(tag[3] or "").translate(PLAIN).strip():
                words.append(word)
            continue
        end_line()
        if tag[1] == "page":
            pages.append(PdfPage(at["width"], at["height"]))
            box = None
        else:
            height = pages[-1].height
            box = Box(at["xMin"], height - at["yMin"], at["xMax"], height - at["yMax"])
    end_line()
    return pages


def lines_by_page(doc: dict, pages: list[PdfPage]) -> dict[int, list[Line]]:
    """In the points of the document's pages. Without pages that have another shape there."""
    out = {}
    for number, page in doc.get("pages", {}).items():
        n, size = int(number), page["size"]
        if not 1 <= n <= len(pages) or min(pages[n - 1].height, pages[n - 1].width, size["height"]) <= 0:
            continue
        pdf = pages[n - 1]
        if abs(pdf.width / pdf.height - size["width"] / size["height"]) > 0.02:
            continue
        f = size["height"] / pdf.height
        out[n] = [Line(t, Box(b.l * f, b.t * f, b.r * f, b.b * f)) for t, b in pdf.lines]
    return out


# ---------- captions ----------


@dataclass
class Found:
    """A caption in the PDF. home: the Docling block (all its refs, if two were joined) that holds its first line."""

    text: str
    box: Box
    home: tuple[str, ...] | None
    missed: int  # lines after the first that are in no Docling block, although the first one is


def letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def readable(text: str) -> bool:
    """False if a font doesn't say which letters its shapes are."""
    return not any(unicodedata.category(c) in ("Cc", "Cn", "Co", "Cs") or c == "\ufffd" for c in text)


def inside(line: Box, block: Box, pad: float = 2.0) -> bool:
    x, y = (line.l + line.r) / 2, (line.t + line.b) / 2
    return block.l - pad <= x <= block.r + pad and block.b - pad <= y <= block.t + pad


def captions_on_page(lines: list[Line], homes: list[tuple[str, ...] | None]) -> list[Found]:
    """Lines that start with "Figure N", each with the lines that go on. A line that Docling has in another block is no part of it."""
    starts = [i for i, line in enumerate(lines) if is_figure_pattern(line.text) and not is_body_mention(line.text)]
    out = []
    for i in starts:
        (text, box), last, used, missed = lines[i], lines[i].box, {i}, 0
        while len(text) <= MAX_CHARS:
            height, options = last.t - last.b, []
            for j, (other, at) in enumerate(lines):
                if j in used or j in starts or homes[j] not in (None, homes[i]) or is_table_caption(other):
                    continue
                if homes[j] is None and NOTE_RE.match(other):
                    continue
                same_line = abs(at.t - last.t) < 0.4 * height and 0 <= at.l - last.r < SAME_LINE
                below = -0.4 * height <= last.b - at.t <= LINE_GAP * height and at.t < last.t - 0.3 * height
                if same_line or (below and h_overlap(at, box) > 0 and abs((at.t - at.b) - height) <= 0.25 * height):
                    options.append((not same_line, -at.t, at.l, j))
            if not options:
                break
            j = min(options)[3]
            used.add(j)
            missed += homes[i] is not None and homes[j] is None
            text += ("" if re.search(r"\w-$", text) else " ") + lines[j].text
            last, box = lines[j].box, box.union(lines[j].box)
        out.append(Found(text, box, homes[i], missed))
    return out


def find_captions(doc: dict, pages: list[PdfPage]) -> PdfCaptions:
    texts = {t["self_ref"]: t for t in doc.get("texts", [])}
    result = PdfCaptions(doc, len(texts))
    if not doc.get("pictures"):
        return result
    unit_of = {ref: tuple(u.refs) for u in candidates(doc) for ref in u.refs}
    of_tables = {c["$ref"] for t in doc.get("tables", []) for c in t.get("captions", [])}
    blocks = defaultdict(list)  # page -> (refs, box) of texts and tables
    for _, item, page, box in _texts({"texts": [*doc.get("texts", []), *doc.get("tables", [])]}, page_heights(doc)):
        blocks[page].append((unit_of.get(item["self_ref"], (item["self_ref"],)), box))
    with_pictures = {p["prov"][0]["page_no"] for p in doc["pictures"] if p.get("prov")}
    found: list[tuple[int, Found]] = []
    pages_with = defaultdict(set)
    for page, lines in lines_by_page(doc, pages).items():
        homes = [next((refs for refs, box in blocks[page] if inside(line.box, box)), None) for line in lines]
        for caption in captions_on_page(lines, homes):
            pages_with[letters(caption.text)].add(page)
            if page in with_pictures:
                found.append((page, caption))

    together = defaultdict(list)  # the captions that Docling has in one block
    for page, caption in found:
        together[page, caption.home].append(caption)
    new = []
    for page, caption in found:
        mine = letters(caption.text)
        if FIG_ONLY_RE.match(caption.text) or not readable(caption.text) or len(pages_with[mine]) >= MIN_PAGES:
            continue
        if caption.home is not None:
            verdict = judge(caption, together[page, caption.home], texts, unit_of, of_tables)
            if verdict == "misread":
                result.misread.add(caption.home[0])
            if verdict != "damaged":
                continue
            result.damaged.update(caption.home)
        known = (texts[refs[0]] for refs, _ in blocks[page] if refs[0] in texts)
        if not any(letters(t.get("text", "")) == mine for t in known):  # added by an earlier run
            new.append(_block(len(texts) + len(new), page, caption))
    if new:
        body = {**doc["body"], "children": [*doc["body"].get("children", []), *({"$ref": t["self_ref"]} for t in new)]}
        result.doc = {**doc, "texts": [*doc["texts"], *new], "body": body}
    return result


def judge(caption: Found, together: list[Found], texts: dict[str, dict], unit_of: dict, of_tables: set[str]) -> str:
    """What Docling made of a caption: "good" (or no caption, on purpose), "misread" (a few letters), or "damaged"."""
    refs = caption.home
    if refs[0] not in texts or refs[0] in of_tables or texts[refs[0]].get("label") in ("page_header", "page_footer"):
        return "good"
    docling, mine = " ".join(texts[r].get("text", "") for r in refs), letters(caption.text)
    theirs = letters(docling)
    if refs[0] not in unit_of and is_figure_pattern(docling):  # the candidate step left it out
        return "good"
    words = [sorted(letters(w) for w in text.split()) for text in (docling, caption.text)]
    match = SequenceMatcher(None, theirs, mine, autojunk=False)
    kind, _, _, start, end = match.get_opcodes()[-1] if mine else ("equal", 0, 0, 0, 0)
    cut_off = kind == "insert" and end - start >= CUT_OFF
    if len(together) == 1 and (words[0] == words[1] or (match.ratio() >= SIMILAR and not cut_off)):
        return "misread" if not is_figure_pattern(docling) else "good"
    if caption.missed > 1:  # Docling loses the last line of a caption. More than that is a text below it.
        return "good"
    return "good" if len(theirs) > LONGER * sum(len(letters(c.text)) for c in together) else "damaged"


def _block(number: int, page: int, caption: Found) -> dict:
    """`orig` is empty, because Docling didn't read it. Like a caption that the cascade read."""
    b = caption.box
    box = {"l": b.l, "t": b.t, "r": b.r, "b": b.b, "coord_origin": "BOTTOMLEFT"}
    return {"self_ref": f"#/texts/{number}", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body", "label": "caption",
            "prov": [{"page_no": page, "bbox": box, "charspan": [0, len(caption.text)]}], "orig": "", "text": caption.text}  # fmt: skip


# ---------- the final document ----------


def drop_unused(doc: dict, first: int) -> tuple[dict, dict[str, str]]:
    """Take out the text blocks from number `first` on that are no picture's caption, and close the gaps in the numbers.
    Changes doc (the copy that apply_captions made). Returns it, and {old ref: new ref} of the blocks that stay."""
    used = {c["$ref"] for p in doc["pictures"] for c in p.get("captions", [])}
    kept = [t for t in doc["texts"][first:] if t["self_ref"] in used]
    renamed = {t["self_ref"]: f"#/texts/{first + i}" for i, t in enumerate(kept)}
    gone = {t["self_ref"] for t in doc["texts"][first:]} - used
    if gone:
        doc["texts"] = doc["texts"][:first] + kept
        for t in kept:
            t["self_ref"] = renamed[t["self_ref"]]
        for node in [doc["body"], *doc.get("groups", []), *doc["texts"], *doc["pictures"], *doc.get("tables", [])]:
            for key in ("children", "captions"):
                if node.get(key):
                    node[key] = [{**c, "$ref": renamed.get(c["$ref"], c["$ref"])} for c in node[key] if c["$ref"] not in gone]
    return doc, renamed
