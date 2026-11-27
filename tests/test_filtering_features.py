import base64
import csv
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.filtering.features import COLUMNS, Box, doc_rows, dump, same_box, same_image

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
        assert reader.fieldnames == COLUMNS
        labels = {r["ref"]: r["label"] for r in reader}
    assert labels == {"#/pictures/0": "header_footer", "#/pictures/1": "", "#/pictures/2": "", "#/pictures/3": "none", "#/pictures/4": ""}
