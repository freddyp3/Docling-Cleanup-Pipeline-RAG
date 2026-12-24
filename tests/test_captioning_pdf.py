"""Captions from the PDF's own text: reading pdftotext's output, what counts as lost or damaged, and the final document."""

import copy
import json
import shutil

import pytest

from src.captioning.assign import Box, tree_problems
from src.captioning.model import correct
from src.captioning.pdf_text import Line, PdfPage, find_captions, parse_pages, read_pages
from tests.test_captioning import H, W, caps, make_doc
from tests.test_captioning_v2 import PIC, model

BELOW = (150, 290, 450, 280)


def page(*lines) -> PdfPage:
    """lines: ((l, t, r, b), text)"""
    return PdfPage(W, H, [Line(text, Box(*box)) for box, text in lines])


def fix(doc, *pages, **kw):
    """The corrected document, and the text of every picture's caption."""
    before = copy.deepcopy(doc)
    pdf = find_captions(doc, list(pages))
    out, predictions = correct(pdf.doc, model(**kw), pdf=pdf)
    assert doc == before and tree_problems(out) == []
    texts = {t["self_ref"]: t["text"] for t in out["texts"]}
    assert [t["self_ref"] for t in out["texts"]] == [f"#/texts/{i}" for i in range(len(texts))]  # no gaps in the numbers
    assert out["texts"][: len(doc["texts"])] == [{**t, "parent": n["parent"]} for t, n in zip(doc["texts"], out["texts"])]
    given = [" ".join(texts[r] for r in refs) for refs in caps(out).values()]
    assert [p["text"] for p in predictions] == given
    assert [p["refs"].split() for p in predictions] == list(caps(out).values())
    return out, given


def one_picture(*texts):
    return make_doc(pictures=[(1, PIC, [])], texts=[(1, box, label, text) for box, label, text in texts])


# ---------- pdftotext ----------

XML = """<html><head><title>Figure 9 of a &lt;title&gt;</title></head><body><doc>
<page width="612.0" height="792.0"><flow><block xMin="100" yMin="500" xMax="300" yMax="522">
<line xMin="100" yMin="500" xMax="300" yMax="510"><word xMin="100" yMin="500" xMax="130" yMax="510">Figure</word>
<word xMin="135" yMin="500" xMax="150" yMax="510">1\u20102:</word><word xMin="155" yMin="500" xMax="200" yMax="510">\u201cA&amp;B\u201d</word></line>
<line xMin="100" yMin="512" xMax="200" yMax="522"><word xMin="100" yMin="512" xMax="200" yMax="522">zone</word></line></block></flow></page>
<page width="300.0" height="400.0"></page></doc></body></html>"""


def test_parse_pages():
    first, second = parse_pages(XML)
    assert (first.width, first.height, second.width, second.lines) == (612.0, 792.0, 300.0, [])
    assert first.lines == [('Figure 1-2: "A&B"', Box(100, 292, 300, 282)), ("zone", Box(100, 280, 200, 270))]
    assert parse_pages("") == []


def test_a_pdf_that_cannot_be_read_is_no_error(tmp_path, monkeypatch, caplog):
    broken = tmp_path / "secret_company.pdf"
    broken.write_bytes(b"not a PDF")
    assert read_pages(broken) == [] == read_pages(tmp_path / "missing.pdf")
    monkeypatch.setenv("PATH", "")
    assert read_pages(broken) == []
    assert "no text from the PDF" in caplog.text and "secret_company" not in caplog.text


@pytest.mark.skipif(not shutil.which("pdftotext"), reason="needs poppler")
def test_a_real_pdf(tmp_path):
    content = b"BT /F1 10 Tf 150 282 Td (Figure 1: Map of the area) Tj ET"
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
               b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
               b"<</Length %d>>stream\n%s\nendstream" % (len(content), content), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]  # fmt: skip
    data = b"%PDF-1.4\n" + b"".join(b"%d 0 obj%s endobj\n" % (i, o) for i, o in enumerate(objects, 1)) + b"trailer<</Root 1 0 R/Size 6>>\n%%EOF"
    (tmp_path / "a.pdf").write_bytes(data)
    (read,) = read_pages(tmp_path / "a.pdf")
    assert (read.width, read.height, [line.text for line in read.lines]) == (612, 792, ["Figure 1: Map of the area"])
    pdf = find_captions(one_picture(), [read])
    assert [t["text"] for t in pdf.doc["texts"]] == ["Figure 1: Map of the area"]


# ---------- lost and damaged captions ----------


def test_a_caption_that_docling_never_read():
    out, given = fix(one_picture(), page((BELOW, "Figure 1: Map of the"), ((150, 278, 250, 268), "northern area")))
    assert given == ["Figure 1: Map of the northern area"]
    new = out["texts"][0]
    assert (new["label"], new["orig"], new["parent"]) == ("caption", "", {"$ref": "#/pictures/0"})
    assert new["prov"][0]["bbox"] == {"l": 150, "t": 290, "r": 450, "b": 268, "coord_origin": "BOTTOMLEFT"}


@pytest.mark.parametrize("block, lines", [
    ("Figure 1: Assays, Drill Hole 1274-", [(BELOW, "Figure 1: Assays, Drill Hole 1274-"), ((150, 278, 200, 268), "16-224 at 216 m")]),  # cut off
    ("Figure |; Sssa DTI Ho", [(BELOW, "Figure 1: Assays, Drill Hole 1274-16-224 at 216 m")]),  # wrong letters everywhere
])  # fmt: skip
def test_a_damaged_block_gives_way_but_stays_in_the_document(block, lines):
    out, given = fix(one_picture((BELOW, "caption", block)), page(*lines))
    assert given == ["Figure 1: Assays, Drill Hole 1274-16-224 at 216 m"]
    assert out["texts"][0]["text"] == block and out["texts"][0]["parent"] == {"$ref": "#/body"}


def test_two_captions_that_docling_glued_together():
    doc = make_doc(
        pictures=[(1, (50, 600, 290, 300), []), (1, (310, 600, 550, 300), [])],
        texts=[(1, (60, 290, 540, 280), "caption", "Figure 1a: North Figure 1b: South")],
    )
    _, given = fix(doc, page(((60, 290, 280, 280), "Figure 1a: North"), ((320, 290, 540, 280), "Figure 1b: South")))
    assert given == ["Figure 1a: North", "Figure 1b: South"]


def test_a_few_wrong_letters_keep_doclings_block():
    """"rigure" is no "Figure", so without the PDF the block isn't known as a caption."""
    doc = one_picture(((150, 290, 450, 280), "text", "rigure 9-4: Resistivity of the horizon"))
    assert caps(correct(doc, model())[0]) == {"#/pictures/0": []}
    out, given = fix(doc, page((BELOW, "Figure 9-4: Resistivity of the horizon")))
    assert given == ["rigure 9-4: Resistivity of the horizon"] and len(out["texts"]) == 1


def test_a_text_below_the_caption_is_no_part_of_it():
    known = (((150, 278, 450, 268), "text", "The area was mapped in 2021."),)
    lines = [(BELOW, "Figure 1: Map"), ((150, 278, 450, 268), "The area was mapped in 2021.")]
    assert fix(one_picture(*known), page(*lines))[1] == ["Figure 1: Map"]
    # Docling has the caption, and more than one line below it is in no block: a legend, not the end of the caption
    legend = [((150, 278 - 11 * i, 450, 268 - 11 * i), f"unit {i} of the legend") for i in range(3)]
    out, given = fix(one_picture((BELOW, "caption", "Figure 1: Map")), page((BELOW, "Figure 1: Map"), *legend))
    assert given == ["Figure 1: Map"] and len(out["texts"]) == 1


# ---------- nothing is added ----------


@pytest.mark.parametrize("line", [
    "Figure 1 shows the map.", "In Figure 1, the map", "Table 1: Assays", "Figure 1:", "Figure 1: \ue001\ue002\ue003", "Map of the area",
])  # fmt: skip
def test_lines_that_are_no_caption(line):
    out, given = fix(one_picture(), page((BELOW, line)))
    assert given == [""] and out["texts"] == []


def test_a_line_on_every_page_is_a_header():
    doc = make_doc(pictures=[(p, PIC, []) for p in (1, 2, 3)], texts=[], pages=(1, 2, 3))
    assert fix(doc, *[page((BELOW, "Exhibit 99.1 Report"))] * 3)[1] == ["", "", ""]


def test_blocks_that_are_left_out_on_purpose_stay_out():
    for label, text in (("page_footer", "Exhibit 99.1 Rep0rt of the year"), ("text", "Figure 1 shows the map of the area")):
        assert fix(one_picture((BELOW, label, text)), page((BELOW, "Exhibit 99.1 Report of the year")))[1][0] != "Exhibit 99.1 Report of the year"


def test_a_paragraph_is_not_taken_apart():
    text = "Figure 1: Map and a long paragraph about the history of the area, which goes on for a while and ends here."
    doc = one_picture(((100, 290, 500, 250), "text", "The report has this. " + text))
    assert len(find_captions(doc, [page(((100, 290, 500, 280), "Figure 1: Map"))]).doc["texts"]) == 1


def test_a_caption_that_nobody_uses_is_dropped():
    """Docling didn't find the second figure, so its caption is far from any picture. The number after it closes the gap."""
    doc = make_doc(pictures=[(1, (100, 700, 300, 650), []), (1, (320, 300, 550, 100), [])], texts=[(1, (320, 700, 550, 650), "text", "Body.")])
    lines = [((100, 60, 300, 50), "Figure 1: Nobody's"), ((320, 95, 550, 85), "Figure 2: Used")]
    out, given = fix(doc, page(*lines), distance=-3.0, usual_side=0.0)
    assert given == ["", "Figure 2: Used"]
    assert [t["text"] for t in out["texts"]] == ["Body.", "Figure 2: Used"] and caps(out)["#/pictures/1"] == ["#/texts/1"]
    assert "Nobody" not in json.dumps(out) and "#/texts/2" not in json.dumps(out)


def test_a_second_run_adds_nothing():
    doc = one_picture((BELOW, "caption", "Figure 1: Assays, Drill Hole 1274-"))
    lines = page((BELOW, "Figure 1: Assays, Drill Hole 1274-"), ((150, 278, 200, 268), "16-224 at 216 m"))
    once, _ = fix(doc, lines)
    pdf = find_captions(once, [lines])
    assert correct(pdf.doc, model(), pdf=pdf)[0] == once


def test_pages_that_do_not_fit_the_document():
    doc = one_picture()
    assert find_captions(doc, []).doc == doc == find_captions(doc, [PdfPage(792, 612, page((BELOW, "Figure 1: Map")).lines)]).doc
    # the same shape at another size: the place is scaled
    half = PdfPage(W / 2, H / 2, [Line("Figure 1: Map", Box(75, 145, 225, 140))])
    assert fix(doc, half)[1] == ["Figure 1: Map"]


def test_a_document_without_pictures_or_texts():
    for doc in (make_doc([], []), make_doc([], [(1, BELOW, "caption", "Figure 1")])):
        pdf = find_captions(doc, [page((BELOW, "Figure 1: Map"))])
        assert correct(pdf.doc, model(), pdf=pdf)[0] == doc
