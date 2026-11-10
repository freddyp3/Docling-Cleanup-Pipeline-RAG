import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.review_tool.cache import dhash, to_topleft
from src.review_tool.export import apply_decisions, export_docling, write_diff
from src.review_tool.grouping import group_pictures
from src.review_tool.server import ReviewState
from src.review_tool.store import AnnotationStore

# ---------- helpers ----------


def png_uri(color_split: float, size=(60, 40)) -> str:
    """A two-tone image: the split position controls what the hash looks like."""
    img = Image.new("RGB", size, "white")
    cut = int(size[0] * color_split)
    img.paste((0, 0, 0), (0, 0, cut, size[1]))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def picture(i: int, page: int, uri: str, layer: str, captions=()):
    return {
        "self_ref": f"#/pictures/{i}",
        "content_layer": layer,
        "label": "picture",
        "prov": [{"page_no": page, "bbox": {"l": 10, "t": 780, "r": 70, "b": 740, "coord_origin": "BOTTOMLEFT"}}],
        "captions": [{"$ref": r} for r in captions],
        "image": {"mimetype": "image/png", "uri": uri},
        "annotations": [],
    }


def text(i: int, page: int, s: str, label="caption"):
    return {
        "self_ref": f"#/texts/{i}",
        "label": label,
        "text": s,
        "prov": [{"page_no": page, "bbox": {"l": 10, "t": 730, "r": 300, "b": 720, "coord_origin": "BOTTOMLEFT"}}],
    }


def make_doc(pictures, texts, n_pages=2):
    return {
        "pictures": pictures,
        "texts": texts,
        "pages": {str(p): {"size": {"width": 612.0, "height": 792.0}, "page_no": p} for p in range(1, n_pages + 1)},
    }


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Two docs; the same logo appears in both, plus one real figure with a caption."""
    logo, chart = png_uri(0.3), png_uri(0.8)
    raw_a = make_doc(
        [picture(0, 1, logo, "body"), picture(1, 2, chart, "body")],
        [text(0, 2, "Figure 1: Location map"), text(1, 2, "Figure 2: Geology")],
    )
    post_a = make_doc(
        [picture(0, 1, logo, "furniture"), picture(1, 2, chart, "body", ["#/texts/0"])],
        raw_a["texts"],
    )
    raw_b = make_doc([picture(0, 1, logo, "body")], [])
    post_b = make_doc([picture(0, 1, logo, "furniture")], [])
    for stage, docs in (("01_raw_docling", (raw_a, raw_b)), ("02_post_processed", (post_a, post_b))):
        (tmp_path / stage).mkdir()
        for name, d in zip(("doc_a", "doc_b"), docs):
            (tmp_path / stage / f"{name}.json").write_text(json.dumps(d))
    (tmp_path / "00_source_pdfs").mkdir()
    return tmp_path


# ---------- unit tests ----------


def test_to_topleft_flips_y():
    bbox = {"l": 10, "t": 780, "r": 70, "b": 740, "coord_origin": "BOTTOMLEFT"}
    assert to_topleft(bbox, 792) == [10, 12, 70, 52]
    assert to_topleft({**bbox, "coord_origin": "TOPLEFT"}, 792) == [10, 780, 70, 740]


def test_dhash_same_image_same_hash_and_different_images_differ():
    a = Image.open(io.BytesIO(base64.b64decode(png_uri(0.3).split(",")[1])))
    b = Image.open(io.BytesIO(base64.b64decode(png_uri(0.3, size=(120, 80)).split(",")[1])))
    c = Image.open(io.BytesIO(base64.b64decode(png_uri(0.8).split(",")[1])))
    assert dhash(a) == dhash(b)  # resized copy
    assert dhash(a) != dhash(c)


def test_grouping_identical_near_and_far():
    items = [
        (("d", 0), 0b0, 1.0),
        (("d", 1), 0b0, 1.0),
        (("d", 2), 0b111, 1.0),  # 3 bits away -> same group
        (("d", 3), 2**64 - 1, 1.0),  # far away -> own group
    ]
    groups = group_pictures(items, max_distance=5)
    assert sorted(map(sorted, groups)) == [[("d", 0), ("d", 1), ("d", 2)], [("d", 3)]]


def test_grouping_splits_on_aspect_ratio():
    items = [(("d", 0), 0, 1.0), (("d", 1), 0, 3.0)]
    assert len(group_pictures(items)) == 2


def test_grouping_does_not_chain():
    # A~B (4 bits) and B~C (4 bits) but A and C are 8 bits apart.
    a, b, c = 0, 0b1111, 0b11111111
    items = [(("d", 0), a, 1.0), (("d", 1), a, 1.0), (("d", 2), b, 1.0), (("d", 3), c, 1.0)]
    groups = group_pictures(items, max_distance=5)
    assert not any(("d", 0) in g and ("d", 3) in g for g in groups)


def test_store_update_remove_validate_and_reload(tmp_path):
    store = AnnotationStore(tmp_path)
    store.update("doc", "#/pictures/0", {"furniture": "logo", "note": "x"})
    store.update("doc", "#/pictures/0", {"note": None})
    assert store.get("doc", "#/pictures/0")["furniture"] == "logo"
    assert "note" not in store.get("doc", "#/pictures/0")
    with pytest.raises(ValueError):
        store.update("doc", "#/pictures/0", {"furniture": "banana"})
    with pytest.raises(ValueError):
        store.update("doc", "#/pictures/0", {"surprise": 1})
    assert AnnotationStore(tmp_path).get("doc", "#/pictures/0")["furniture"] == "logo"


def test_apply_decisions():
    doc = make_doc(
        [picture(0, 1, "", "body"), picture(1, 1, "", "furniture"), picture(2, 1, "", "body", ["#/texts/0"])],
        [],
    )
    apply_decisions(
        doc,
        {
            "#/pictures/0": {"furniture": "logo"},
            "#/pictures/1": {"furniture": "none"},
            "#/pictures/2": {"furniture": "none", "fixed": True, "captions": ["#/texts/5"]},
        },
    )
    p0, p1, p2 = doc["pictures"]
    assert p0["content_layer"] == "furniture"
    assert p0["annotations"][0]["predicted_classes"][0]["class_name"] == "logo"
    assert p1["content_layer"] == "body" and p1["annotations"] == []
    assert p2["captions"] == [{"$ref": "#/texts/5"}]
    # Applying twice doesn't stack classification annotations.
    apply_decisions(doc, {"#/pictures/0": {"furniture": "decorative"}})
    assert len(p0["annotations"]) == 1
    assert p0["annotations"][0]["predicted_classes"][0]["class_name"] == "decorative"


# ---------- end to end on a tiny data folder ----------


def test_review_flow(data_dir):
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None)

    groups = {tuple(map(tuple, g["members"])): g for g in state.groups()}
    logo_group = groups[(("doc_a", 0), ("doc_b", 0))]
    assert logo_group["n_docs"] == 2 and logo_group["furniture02"] == 2

    # One decision covers the logo in both docs.
    state.decide_group(logo_group["id"], "logo")
    assert state.entry("doc_a", 0)["furniture"] == "logo"
    assert state.entry("doc_b", 0)["furniture"] == "logo"

    # Wrong group: pulled out, decision cleared, now its own group.
    state.store.update("doc_b", "#/pictures/0", {"ungrouped": True, "furniture": None, "furniture_source": None})
    ids = [g["id"] for g in state.groups()]
    assert "u:doc_b:0" in ids
    assert state.entry("doc_b", 0).get("furniture") is None

    # Real figure enters the figure queue once marked not furniture.
    chart_group = next(g for g in state.groups() if ["doc_a", 1] in map(list, g["members"]))
    state.decide_group(chart_group["id"], "none")
    queue = state.figure_queue()
    assert [(q["doc"], q["idx"], q["has_caption"], q["added_by_02"]) for q in queue] == [("doc_a", 1, True, True)]

    # Caption fix -> diff and export reflect it.
    state.store.update(
        "doc_a",
        "#/pictures/1",
        {"caption_verdict": "incorrect", "captions": ["#/texts/1"], "fixed": True, "note": "wrong figure"},
    )
    diff = write_diff(data_dir, log=lambda *_: None).read_text()
    assert '"Figure 1: Location map" → "Figure 2: Geology"' in diff and "wrong figure" in diff

    assert export_docling(data_dir, log=lambda *_: None) == 2
    out = json.loads((data_dir / "03_manual_refined" / "docling" / "doc_a.json").read_text())
    assert out["pictures"][0]["content_layer"] == "furniture"
    assert out["pictures"][1]["captions"] == [{"$ref": "#/texts/1"}]


def test_undo_steps_back_one_change_at_a_time(data_dir):
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None)
    logo_gid = next(g["id"] for g in state.groups() if g["size"] == 2)

    state.decide_group(logo_gid, "logo")  # step 1: both logos
    state.decide_group(logo_gid, "decorative")  # step 2: changed my mind
    state.ungroup("doc_b", 0)  # step 3
    state.update_picture("doc_b", 0, {"furniture": "other"})  # step 4

    assert state.undo()["focus"] == ["doc_b", 0]  # undoes step 4
    assert "furniture" not in state.entry("doc_b", 0)

    state.undo()  # step 3: back in the group with its old decision
    assert not state.entry("doc_b", 0).get("ungrouped")
    assert state.entry("doc_b", 0)["furniture"] == "decorative"

    state.undo()  # step 2
    assert state.entry("doc_a", 0)["furniture"] == "logo" and state.entry("doc_b", 0)["furniture"] == "logo"

    state.undo()  # step 1: no entries at all, as before
    assert state.entry("doc_a", 0) == {} and state.entry("doc_b", 0) == {}
    assert state.undo() is None

    # Undo is saved to disk, not just memory.
    assert AnnotationStore(data_dir / "03_manual_refined" / "annotations").get("doc_a", "#/pictures/0") == {}


def test_odd_members_are_flagged_and_shown_first(data_dir):
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None)
    # Make doc_b's logo look like a full-page body figure that happens to hash like the logo.
    state.docs["doc_b"]["pictures"][0].update(area_frac=0.4, layer02="body")
    state.docs["doc_a"]["pictures"][0]["area_frac"] = 0.005
    g = next(g for g in state.groups() if g["size"] == 2)
    assert g["n_odd"] == 1
    assert g["members"][0] == ("doc_b", 0)  # odd member first
    assert g["rep"] == ("doc_a", 0)  # list thumbnail is a typical member

    # A normal group has none.
    state.docs["doc_b"]["pictures"][0].update(area_frac=0.006, layer02="furniture")
    assert next(g for g in state.groups() if g["size"] == 2)["n_odd"] == 0


def test_bad_edit_leaves_no_undo_step(data_dir):
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None)
    with pytest.raises(ValueError):
        state.update_picture("doc_a", 0, {"furniture": "banana"})
    assert state.undo() is None
