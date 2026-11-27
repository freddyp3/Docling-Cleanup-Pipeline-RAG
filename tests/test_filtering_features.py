import base64
import csv
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.filtering.features import Box, columns, doc_rows, dump, keyword_columns, same_box, same_image

W, H = 600.0, 800.0


def png_uri(split: float, size=(60, 40)) -> str:
    """Two-tone image; the split position decides what its dHash looks like."""
    img = Image.new("RGB", size, "white")
    img.paste((0, 0, 0), (0, 0, int(size[0] * split), size[1]))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def bl(x0, y0, x1, y1):
    """A top-left box in points -> Docling's bottom-left bbox."""
    return {"l": x0, "t": H - y0, "r": x1, "b": H - y1, "coord_origin": "BOTTOMLEFT"}


def picture(i, page, box, uri="", captions=()):
    return {
        "self_ref": f"#/pictures/{i}",
        "prov": [{"page_no": page, "bbox": bl(*box)}],
        "captions": [{"$ref": c} for c in captions],
        "image": {"uri": uri},
    }


def text(i, page, box, label="text"):
    return {"self_ref": f"#/texts/{i}", "label": label, "text": "t", "prov": [{"page_no": page, "bbox": bl(*box)}]}


@pytest.fixture
def doc() -> dict:
    """4 pages. A header logo at the top of pages 1-3; a figure on page 2; the same logo bigger on page 4."""
    logo, chart = png_uri(0.3), png_uri(0.8)
    pictures = [
        picture(0, 1, (30, 20, 130, 60), logo),
        picture(1, 2, (31, 21, 131, 61), logo),  # 1 pt off: still the same box
        picture(2, 3, (30, 20, 130, 60), logo),
        picture(3, 2, (100, 300, 500, 600), chart, ["#/texts/1"]),
        picture(4, 4, (200, 400, 400, 480), logo),  # same image, different box
    ]
    texts = [text(0, 1, (140, 25, 400, 45), "page_header"), text(1, 2, (100, 610, 500, 630), "caption")]
    pages = {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in range(1, 5)}
    return {"pictures": pictures, "texts": texts, "pages": pages}


def by_ref(rows):
    return {r["ref"]: r for r in rows}


def test_position_size_and_shape(doc):
    r = by_ref(doc_rows("d", doc, {}))["#/pictures/0"]
    assert (r["x0"], r["y0"], r["x1"], r["y1"]) == pytest.approx((30 / W, 20 / H, 130 / W, 60 / H))
    assert r["edge_dist"] == pytest.approx(20 / H)  # nearer the top than the bottom
    assert r["width"] == pytest.approx(100 / W) and r["height"] == pytest.approx(40 / H)
    assert r["aspect"] == pytest.approx(100 / 40)  # in points
    assert (r["page"], r["n_pages"]) == (1, 4)


def test_repeats_are_counted_in_other_pages(doc):
    rows = by_ref(doc_rows("d", doc, {}))
    header = rows["#/pictures/0"]
    assert header["repeat_box_pages"] == 2 and header["repeat_box_share"] == pytest.approx(2 / 4)
    # The image also repeats on page 4, in a different box.
    assert header["repeat_hash_pages"] == 3
    figure = rows["#/pictures/3"]
    assert (figure["repeat_box_pages"], figure["repeat_hash_pages"]) == (0, 0)


def test_docling_context(doc):
    rows = by_ref(doc_rows("d", doc, {}))
    assert rows["#/pictures/0"]["near_page_header_footer"] == 1  # page_header 10 pt to its right
    assert rows["#/pictures/1"]["near_page_header_footer"] == 0  # no page_header on page 2
    assert (rows["#/pictures/3"]["has_caption"], rows["#/pictures/0"]["has_caption"]) == (1, 0)


def test_same_box_and_same_image():
    a = Box(30, 20, 130, 60, W, H)
    assert same_box(a, Box(31, 21, 131, 61, W, H))
    assert not same_box(a, Box(30, 20, 130 + 0.03 * W, 60, W, H))
    assert same_image(0b1111, 0b0000) and not same_image(0b111111, 0)
    assert not same_image(None, None)


def test_dump_writes_labels_from_the_annotations(doc, tmp_path: Path):
    (tmp_path / "01_raw_docling").mkdir()
    (tmp_path / "01_raw_docling" / "d.json").write_text(json.dumps(doc))
    ann = tmp_path / "03_manual_refined" / "annotations"
    ann.mkdir(parents=True)
    pics = {"#/pictures/0": {"furniture": "header_footer"}, "#/pictures/3": {"furniture": "none"}}
    (ann / "d.json").write_text(json.dumps({"doc": "d", "pictures": pics}))

    out = dump(tmp_path, ["d"], tmp_path / "features" / "dev_features.csv", log=lambda *_: None)
    with out.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == columns([])  # no logo_keywords.json: no keyword columns
        labels = {r["ref"]: r["label"] for r in reader}
    assert labels == {"#/pictures/0": "header_footer", "#/pictures/1": "", "#/pictures/2": "", "#/pictures/3": "none", "#/pictures/4": ""}


# ---------- logo, other and decorative features ----------


def solid_uri(colours, size=(60, 40)) -> str:
    """An image split into vertical stripes of the given colours."""
    img = Image.new("RGB", size, "white")
    step = size[0] // len(colours)
    for i, c in enumerate(colours):
        img.paste(c, (i * step, 0, (i + 1) * step if i < len(colours) - 1 else size[0], size[1]))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ink_uri(size=(120, 40)) -> str:
    """A signature-like image: white with one thin black stroke."""
    img = Image.new("RGB", size, "white")
    img.paste((0, 0, 0), (10, 20, 110, 22))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def cover_doc() -> dict:
    """3 pages. Page 1: a logo with "Prepared by:" beside it, a second small logo, a captioned cover photo.
    Page 3 (last): a signature with a sign-off caption, a P.Geo. name beside it and a signature-page header."""
    logo = solid_uri([(200, 0, 0), (0, 0, 200)])
    pictures = [
        picture(0, 1, (50, 600, 150, 640), logo),  # logo
        picture(1, 1, (400, 600, 450, 630), solid_uri([(0, 150, 0)])),  # second small logo
        picture(2, 1, (100, 100, 500, 400), solid_uri([(10, 20, 30), (90, 80, 70), (200, 180, 160)]), ["#/texts/2"]),
        picture(3, 3, (100, 500, 250, 540), ink_uri(), ["#/texts/5"]),  # signature
    ]
    texts = [
        text(0, 1, (160, 610, 400, 625)),  # 10 pt right of the logo
        text(1, 1, (100, 50, 500, 70)),
        text(2, 1, (100, 405, 500, 420), "caption"),
        text(3, 3, (100, 100, 500, 120), "section_header"),
        text(4, 3, (100, 545, 400, 560)),  # 5 pt below the signature
        text(5, 3, (100, 480, 400, 495), "caption"),
        text(6, 3, (100, 700, 500, 720)),
    ]
    words = {
        0: "Prepared by: ACME Geological",
        1: "NI 43-101 Technical Report",
        2: "Photo 1 – Site overview",
        3: "Date and Signature Page",
        4: "John Doe, P.Geo.",
        5: "'Signed and Sealed' John Doe",
        6: "Updated in 2024",
    }
    for i, s in words.items():
        texts[i]["text"] = s
    pages = {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in range(1, 4)}
    return {"pictures": pictures, "texts": texts, "pages": pages}


KW = ["Prepared by:", "Report", "Prepared for"]


def test_keyword_columns_one_per_keyword_near_scope_marked():
    assert keyword_columns(["Prepared by:", "Prepared for:", "Prepared for", "Report"]) == {
        "kw_near_prepared_by": "Prepared by:",
        "kw_near_prepared_for": "Prepared for:",
        "kw_prepared_for": "Prepared for",
        "kw_report": "Report",
    }
    assert columns(KW)[:5] == ["doc", "ref", "page", "n_pages", "label"]
    assert len(columns(KW)) == len(set(columns(KW)))  # each feature once


def test_logo_features(cover_doc):
    rows = by_ref(doc_rows("d", cover_doc, {}, KW))
    logo, photo = rows["#/pictures/0"], rows["#/pictures/2"]
    assert (logo["on_page1"], logo["on_last_page"], logo["page_frac"]) == (1, 0, pytest.approx(1 / 3))
    # "Prepared by:" is beside the logo but far from the photo; "Report" counts anywhere on the page.
    assert (logo["kw_near_prepared_by"], logo["kw_report"], logo["kw_prepared_for"]) == (1, 1, 0)
    assert (photo["kw_near_prepared_by"], photo["kw_report"]) == (0, 1)
    assert logo["page1_and_keyword"] == 1
    assert logo["n_colours"] == 2 and logo["white_share"] == 0
    # The other small uncaptioned picture is a possible logo; the captioned photo isn't.
    assert logo["n_possible_logos"] == 1 and photo["n_possible_logos"] == 2
    assert logo["n_texts_page"] == 3


def test_other_features(cover_doc):
    sig = by_ref(doc_rows("d", cover_doc, {}, KW))["#/pictures/3"]
    assert sig["on_last_page"] == 1 and sig["page1_and_keyword"] == 0
    assert sig["white_share"] > 0.9 and sig["grey_share"] == 1.0
    # "Updated" is not "Dated"; "signed" comes from the caption line, which is also text on the page.
    assert (sig["sig_p_geo"], sig["sig_dated"], sig["sig_signed"], sig["sig_certificate"]) == (1, 0, 1, 0)
    assert (sig["caption_signoff"], sig["near_credentials"], sig["signoff_header"]) == (1, 1, 1)


def test_decorative_features(cover_doc):
    rows = by_ref(doc_rows("d", cover_doc, {}, KW))
    assert (rows["#/pictures/2"]["real_caption"], rows["#/pictures/3"]["real_caption"]) == (1, 0)
    assert rows["#/pictures/2"]["n_colours"] == 3


def test_dump_reads_the_keyword_list(cover_doc, tmp_path: Path):
    (tmp_path / "01_raw_docling").mkdir()
    (tmp_path / "01_raw_docling" / "d.json").write_text(json.dumps(cover_doc))
    ref = tmp_path / "03_manual_refined"
    (ref / "annotations").mkdir(parents=True)
    (ref / "logo_keywords.json").write_text(json.dumps({"keywords": KW, "reviewed": {}}))
    out = dump(tmp_path, ["d"], tmp_path / "f.csv", log=lambda *_: None)
    with out.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == columns(KW)
        assert {r["ref"]: r["kw_report"] for r in reader}["#/pictures/0"] == "1"
