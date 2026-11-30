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


TOP = (0.5, 0.05)  # a picture centred at the top of the page


def test_grouping_identical_near_and_far():
    items = [
        (("d", 0), 0b0, 1.0, TOP),
        (("d", 1), 0b0, 1.0, TOP),
        (("d", 2), 0b111, 1.0, TOP),  # 3 bits away -> same group
        (("d", 3), 2**64 - 1, 1.0, TOP),  # far away -> own group
    ]
    groups = group_pictures(items, max_distance=5)
    assert sorted(map(sorted, groups)) == [[("d", 0), ("d", 1), ("d", 2)], [("d", 3)]]


def test_grouping_splits_on_aspect_ratio():
    items = [(("d", 0), 0, 1.0, TOP), (("d", 1), 0, 3.0, TOP)]
    assert len(group_pictures(items)) == 2


def test_grouping_splits_on_position():
    # The same logo in the header of two pages, and on the cover lower down.
    items = [
        (("d", 0), 0, 2.0, (0.50, 0.05)),
        (("d", 1), 0, 2.0, (0.52, 0.06)),  # 2% / 1% off: same place
        (("d", 2), 0, 2.0, (0.50, 0.75)),  # cover logo: same image, different place
        (("d", 3), 0, 2.0, (0.56, 0.05)),  # 6% to the side: just outside 5%
    ]
    groups = group_pictures(items)
    assert sorted(map(sorted, groups)) == [[("d", 0), ("d", 1)], [("d", 2)], [("d", 3)]]
    # A looser shift puts the side one back with the header logos; position can also be switched off.
    assert [("d", 0), ("d", 1), ("d", 3)] in map(sorted, group_pictures(items, max_shift=0.1))
    assert len(group_pictures(items, max_shift=1.0)) == 1


def test_grouping_does_not_chain():
    # A~B (4 bits) and B~C (4 bits) but A and C are 8 bits apart.
    a, b, c = 0, 0b1111, 0b11111111
    items = [(("d", 0), a, 1.0, TOP), (("d", 1), a, 1.0, TOP), (("d", 2), b, 1.0, TOP), (("d", 3), c, 1.0, TOP)]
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


# ---------- by document: page endpoint, defaults from 02, accept 02 ----------


@pytest.fixture
def page_dir(tmp_path: Path) -> Path:
    """doc_a page 2 has a figure with a caption, a figure without one and a logo; the same logo is
    also on doc_a page 1 and in doc_b. Docling keeps furniture in the body tree (as in the real data)."""
    logo, chart, photo = png_uri(0.3), png_uri(0.8), png_uri(0.5, size=(40, 80))
    texts = [
        text(0, 2, "Figure 1: Location map"),
        {**text(1, 2, "ACME Corp", label="page_header"), "content_layer": "furniture"},
        text(2, 2, "1 Introduction", label="section_header"),
        text(3, 2, "first bullet", label="list_item"),
        text(4, 3, "Text on the last page", label="text"),
    ]
    groups = [{"self_ref": "#/groups/0", "label": "list", "children": [{"$ref": "#/texts/3"}]}]
    order = ["#/pictures/0", "#/texts/1", "#/texts/2", "#/pictures/3", "#/pictures/1", "#/groups/0", "#/pictures/2", "#/texts/4"]

    def doc_a(layers, captions):
        pics = [
            picture(0, 1, logo, layers[0]),
            {**picture(1, 2, chart, "body", captions), "children": [{"$ref": "#/texts/0"}]},
            picture(2, 2, photo, "body"),
            picture(3, 2, logo, layers[1]),
        ]
        doc = make_doc(pics, texts, n_pages=3)
        doc.update(groups=groups, body={"children": [{"$ref": r} for r in order]}, furniture={"children": []})
        return doc

    stages = {
        "01_raw_docling": (doc_a(("body", "body"), []), make_doc([picture(0, 1, logo, "body")], [])),
        "02_post_processed": (
            doc_a(("furniture", "furniture"), ["#/texts/0"]),
            make_doc([picture(0, 1, logo, "furniture")], []),
        ),
    }
    for stage, docs in stages.items():
        (tmp_path / stage).mkdir()
        for name, d in zip(("doc_a", "doc_b"), docs):
            (tmp_path / stage / f"{name}.json").write_text(json.dumps(d))
    (tmp_path / "00_source_pdfs").mkdir()
    return tmp_path


def by_idx(page: dict) -> dict[int, dict]:
    return {p["idx"]: p for p in page["pictures"]}


def test_page_lists_pictures_texts_and_reading_order(page_dir):
    state = ReviewState(page_dir, max_distance=5, log=lambda *_: None)
    page = state.page("doc_a", 2)

    assert (page["doc"], page["page"], page["n_pages"]) == ("doc_a", 2, 3)
    assert [p["idx"] for p in page["pictures"]] == [1, 2, 3]
    assert {t["ref"] for t in page["texts"]} == {"#/texts/0", "#/texts/1", "#/texts/2", "#/texts/3"}

    # Reading order of this page only. The caption sits under its picture, the list item under its
    # (unlisted) group, and furniture is told apart by content_layer, not by which tree it is in.
    assert [(i["ref"], i["label"], i["layer"], i["depth"]) for i in page["items"]] == [
        ("#/texts/1", "page_header", "furniture", 0),
        ("#/texts/2", "section_header", "body", 0),
        ("#/pictures/3", "picture", "furniture", 0),
        ("#/pictures/1", "picture", "body", 0),
        ("#/texts/0", "caption", "body", 1),
        ("#/texts/3", "list_item", "body", 1),
        ("#/pictures/2", "picture", "body", 0),
    ]
    items = {i["ref"]: i for i in page["items"]}
    assert items["#/texts/2"]["text"] == "1 Introduction"
    assert items["#/pictures/1"]["idx"] == 1 and "idx" not in items["#/texts/0"]

    # A page without pictures still lists its items and counts as checked.
    last = state.page("doc_a", 3)
    assert last["pictures"] == [] and [i["ref"] for i in last["items"]] == ["#/texts/4"] and last["checked"]
    with pytest.raises(KeyError):
        state.page("doc_a", 4)


def test_page_defaults_come_from_02_until_a_decision_is_saved(page_dir):
    state = ReviewState(page_dir, max_distance=5, log=lambda *_: None)
    page = state.page("doc_a", 2)
    chart, photo, logo = (by_idx(page)[i] for i in (1, 2, 3))

    # Nothing saved: 02's layer and captions are shown, and nothing counts as decided.
    assert all(p["entry"] == {} and not p["decided"] for p in page["pictures"])
    assert (chart["layer"], chart["captions"], chart["has_caption"]) == ("body", ["#/texts/0"], True)
    assert (photo["layer"], photo["captions"]) == ("body", [])
    assert logo["layer"] == "furniture"
    assert not page["checked"]
    assert page["progress"] == {"pic_pages": 2, "pages_checked": 0}

    # What accepting 02 would save. 02 has no furniture category, so the logo is left alone.
    assert chart["accept"] == {"furniture": "none", "furniture_source": "single", "caption_verdict": "correct"}
    assert photo["accept"] == {"furniture": "none", "furniture_source": "single", "caption_verdict": "intended"}
    assert logo["accept"] is None
    assert logo["group"]["others"] == 2 and logo["group"]["decision"] is None
    assert chart["group"] is None

    # A saved decision replaces the default.
    state.update_picture("doc_a", 1, {"furniture": "logo"})
    state.update_picture("doc_a", 2, {"furniture": "none", "captions": ["#/texts/2"], "fixed": True})
    chart, photo = (by_idx(state.page("doc_a", 2))[i] for i in (1, 2))
    assert chart["layer"] == "furniture" and chart["decided"] and chart["accept"] is None
    assert photo["captions"] == ["#/texts/2"] and not photo["decided"]  # a figure also needs a caption verdict
    assert photo["accept"] == {"caption_verdict": "correct"}


def test_accept_page_is_one_undo_step(page_dir):
    state = ReviewState(page_dir, max_distance=5, log=lambda *_: None)
    state.update_picture("doc_b", 0, {"note": "earlier step"})

    result = state.accept_page("doc_a", 2)
    assert result["count"] == 2 and result["skipped"] == 1  # the logo still needs a category
    assert set(result["entries"]) == {"#/pictures/1", "#/pictures/2"}
    assert state.entry("doc_a", 1)["caption_verdict"] == "correct"
    assert state.entry("doc_a", 2)["caption_verdict"] == "intended"
    assert state.entry("doc_a", 3) == {}
    assert not state.page("doc_a", 2)["checked"]

    undone = state.undo()  # one press takes back the whole page
    assert undone["label"] == "accept 02 on p. 2 (2 pictures)" and undone["focus"] == ["doc_a", 1]
    assert undone["refs"] == [["doc_a", "#/pictures/1"], ["doc_a", "#/pictures/2"]]
    assert state.entry("doc_a", 1) == {} and state.entry("doc_a", 2) == {}
    assert state.entry("doc_b", 0)["note"] == "earlier step"  # the step before it is untouched
    assert AnnotationStore(page_dir / "03_manual_refined" / "annotations").doc("doc_a") == {}

    assert state.undo()["label"] == "note"
    assert state.undo() is None


def test_accept_fills_only_what_is_missing_and_takes_the_category_from_the_group(page_dir):
    state = ReviewState(page_dir, max_distance=5, log=lambda *_: None)
    state.update_picture("doc_b", 0, {"furniture": "logo", "furniture_source": "single"})  # same logo, other doc
    state.update_picture("doc_a", 1, {"furniture": "none"})  # figure, caption not checked yet
    state.update_picture("doc_a", 2, {"furniture": "decorative", "note": "mine"})  # disagrees with 02
    steps = len(state.undo_stack)

    assert state.page("doc_a", 2)["pictures"][2]["group"]["decision"] == "logo"
    result = state.accept_page("doc_a", 2)
    assert result["count"] == 2 and result["skipped"] == 0
    assert len(state.undo_stack) == steps + 1

    assert state.entry("doc_a", 3)["furniture"] == "logo"  # from its group
    assert state.entry("doc_a", 3)["furniture_source"] == "group"
    assert "caption_verdict" not in state.entry("doc_a", 3)  # furniture gets no caption verdict
    assert state.entry("doc_a", 1)["caption_verdict"] == "correct"
    assert state.entry("doc_a", 2)["furniture"] == "decorative" and state.entry("doc_a", 2)["note"] == "mine"

    page = state.page("doc_a", 2)
    assert page["checked"] and page["progress"] == {"pic_pages": 2, "pages_checked": 1}
    summary = next(d for d in state.summary()["docs"] if d["doc"] == "doc_a")
    assert (summary["pic_pages"], summary["pages_checked"]) == (2, 1)

    # "Next" skips checked pages: from page 1 the only undecided picture left is... none on page 2.
    assert state.page("doc_a", 1)["next_undecided"] is None
    state.undo()
    assert state.page("doc_a", 1)["next_undecided"] == 2
    assert state.page("doc_a", 2)["next_undecided"] is None
    state.accept_page("doc_a", 2)

    # Nothing left to accept: no change and no extra undo step.
    assert state.accept_page("doc_a", 2)["count"] == 0
    assert len(state.undo_stack) == steps + 1

    # A group whose members disagree gives no category.
    state.update_picture("doc_b", 0, {"furniture": "header_footer"})
    assert state.accept_page("doc_a", 1) == {"count": 0, "skipped": 1, "entries": {}}


def test_page_and_accept_routes(page_dir):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from src.review_tool.server import make_handler

    state = ReviewState(page_dir, max_distance=5, log=lambda *_: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data)) as res:
            return json.loads(res.read())

    try:
        page = call("/api/page/doc_a/2")
        assert [p["idx"] for p in page["pictures"]] == [1, 2, 3] and len(page["items"]) == 7
        for bad in ("/api/page/doc_a/9", "/api/page/nope/1", "/api/page/doc_a/x"):
            with pytest.raises(urllib.error.HTTPError) as err:
                call(bad)
            assert err.value.code == 404
        assert "order" not in call("/api/doc/doc_a")

        assert call("/api/accept_page", {"doc": "doc_a", "page": 2})["count"] == 2
        assert call("/api/page/doc_a/2")["pictures"][0]["decided"]
        assert call("/api/undo", {})["undone"]["label"].startswith("accept 02")
        assert not call("/api/page/doc_a/2")["pictures"][0]["decided"]
        with pytest.raises(urllib.error.HTTPError) as err:
            call("/api/accept_page", {"doc": "nope", "page": 1})
        assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


# ---------- typed captions ----------


def test_typed_caption_is_validated_and_exported_as_a_new_caption_item(tmp_path):
    store = AnnotationStore(tmp_path)
    with pytest.raises(ValueError):
        store.update("doc", "#/pictures/0", {"caption_text": ["not", "a", "string"]})

    doc = make_doc([picture(0, 1, "", "body", ["#/texts/0"])], [text(0, 1, "Figure 12-4 Results")])
    apply_decisions(
        doc, {"#/pictures/0": {"furniture": "none", "fixed": True, "captions": ["#/texts/0"], "caption_text": "Gold"}}
    )
    pic = doc["pictures"][0]
    assert pic["captions"] == [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}]
    new = doc["texts"][1]
    assert (new["self_ref"], new["label"], new["text"], new["prov"]) == ("#/texts/1", "caption", "Gold", [])
    assert new["parent"] == {"$ref": "#/pictures/0"} and {"$ref": "#/texts/1"} in pic["children"]


def test_typed_caption_counts_as_a_caption_and_shows_in_the_diff(data_dir):
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None)
    state.update_picture("doc_a", 1, {"furniture": "none", "furniture_source": "single"})
    state.update_picture(
        "doc_a", 1, {"caption_verdict": "missing", "captions": [], "caption_text": "Figure 9 Typed", "fixed": True}
    )
    assert state.has_caption("doc_a", 1)
    assert state.figure_queue()[0]["has_caption"] is True
    assert 'typed "Figure 9 Typed"' in write_diff(data_dir, log=lambda *_: None).read_text()

    # Undo takes the typed caption back out.
    state.undo()
    assert "caption_text" not in state.entry("doc_a", 1)


# ---------- checks tab ----------


def test_checklists_map_refs_and_show_checked_state(data_dir):
    checks = data_dir / "03_manual_refined" / "checks"
    checks.mkdir(parents=True)
    (checks / "sig.json").write_text(
        json.dumps(
            {
                "title": "Signatures",
                "description": "d",
                "items": [
                    {"doc": "doc_a", "ref": "#/pictures/1", "kind": "k", "why": "w"},
                    {"doc": "doc_a", "ref": "#/pictures/9", "why": "not in the data"},
                    {"doc": "nope", "ref": "#/pictures/0", "why": "unknown doc"},
                ],
            }
        )
    )
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None)
    [lst] = state.checklists()
    assert (lst["id"], lst["title"], lst["missing"]) == ("sig", "Signatures", 2)
    [item] = lst["items"]
    assert (item["idx"], item["page"], item["why"], item["furniture"], item["checked"]) == (1, 2, "w", None, False)

    # Changing the label from the Checks tab: new label + checked, one undo step.
    state.update_picture("doc_a", 1, {"furniture": "other", "furniture_source": "single", "ungrouped": True, "label_checked": True})
    [item] = state.checklists()[0]["items"]
    assert (item["furniture"], item["checked"]) == ("other", True)
    assert state.undo()["label"] == "other, label checked"
    assert state.checklists()[0]["items"][0]["checked"] is False


def test_no_checks_folder_means_no_lists(data_dir):
    assert ReviewState(data_dir, max_distance=5, log=lambda *_: None).checklists() == []


# ---------- cover pages tab ----------


def test_cover_pages_list_dev_docs_with_their_logos_and_save_keywords(data_dir, tmp_path_factory):
    splits = tmp_path_factory.mktemp("repo") / "splits.json"
    splits.write_text(json.dumps({"dev": ["doc_a"], "test": ["doc_b"]}))
    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None, splits=splits)

    covers = state.covers()
    assert covers["split"] == "dev" and covers["keywords"] == []
    assert [(c["doc"], c["page"], c["logos"], c["reviewed"]) for c in covers["pages"]] == [
        ("doc_a", 1, [], False),
        ("doc_a", 2, [], False),
    ]
    state.update_picture("doc_a", 0, {"furniture": "logo", "furniture_source": "single"})
    assert state.covers()["pages"][0]["logos"] == [0]

    # Keywords: trimmed, empty ones dropped, one copy of each ignoring case.
    covers = state.update_covers({"keywords": [" Prepared for ", "prepared FOR", "", "Inc."]})
    assert covers["keywords"] == ["Prepared for", "Inc."]
    covers = state.update_covers({"doc": "doc_a", "page": 2, "reviewed": True})
    assert [c["reviewed"] for c in covers["pages"]] == [False, True]

    # Saved to a file, so a restart keeps them.
    saved = json.loads((data_dir / "03_manual_refined" / "logo_keywords.json").read_text())
    assert saved == {"keywords": ["Prepared for", "Inc."], "reviewed": {"doc_a": [2]}}
    again = ReviewState(data_dir, max_distance=5, log=lambda *_: None, splits=splits).covers()
    assert again["keywords"] == ["Prepared for", "Inc."] and again["pages"][1]["reviewed"]

    state.update_covers({"doc": "doc_a", "page": 2, "reviewed": False})
    assert json.loads(state.keywords_path.read_text())["reviewed"] == {}

    for bad in (
        {"keywords": "Inc."},
        {"keywords": [1]},
        {"doc": "doc_a", "page": 9, "reviewed": True},
        {"doc": "doc_a", "page": True, "reviewed": True},
        {"doc": "doc_a", "page": 1, "reviewed": "yes"},
        ["not", "an", "object"],
    ):
        with pytest.raises(ValueError):
            state.update_covers(bad)
    with pytest.raises(KeyError):
        state.update_covers({"doc": "nope", "page": 1, "reviewed": True})


def test_cover_pages_without_a_splits_file_use_every_doc(data_dir, tmp_path_factory):
    missing = tmp_path_factory.mktemp("repo") / "splits.json"
    covers = ReviewState(data_dir, max_distance=5, log=lambda *_: None, splits=missing).covers()
    assert covers["split"] == "all"
    assert [(c["doc"], c["page"]) for c in covers["pages"]] == [("doc_a", 1), ("doc_a", 2), ("doc_b", 1), ("doc_b", 2)]


def test_cover_pages_routes(data_dir, tmp_path_factory):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from src.review_tool.server import make_handler

    state = ReviewState(data_dir, max_distance=5, log=lambda *_: None, splits=tmp_path_factory.mktemp("repo") / "none.json")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data)) as res:
            return json.loads(res.read())

    try:
        assert len(call("/api/covers")["pages"]) == 4
        assert call("/api/covers", {"keywords": ["Corp."]})["keywords"] == ["Corp."]
        assert call("/api/covers")["keywords"] == ["Corp."]
        for bad in ({"keywords": "Corp."}, {"doc": "nope", "page": 1, "reviewed": True}, [1, 2]):
            with pytest.raises(urllib.error.HTTPError) as err:
                call("/api/covers", bad)
            assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_label_checked_must_be_true(tmp_path):
    store = AnnotationStore(tmp_path)
    store.update("doc", "#/pictures/0", {"label_checked": True})
    store.update("doc", "#/pictures/0", {"label_checked": None})
    assert "label_checked" not in store.get("doc", "#/pictures/0")
    with pytest.raises(ValueError):
        store.update("doc", "#/pictures/0", {"label_checked": "yes"})


def test_diff_and_export_find_a_doc_whose_name_is_nfd_in_02_and_nfc_in_annotations(tmp_path):
    import unicodedata

    name = "000000001_Corporation_Minière_Exemple"
    nfd, nfc = unicodedata.normalize("NFD", name), unicodedata.normalize("NFC", name)
    assert nfd != nfc
    (tmp_path / "02_post_processed").mkdir()
    doc = make_doc([picture(0, 1, png_uri(0.3), "body")], [text(0, 1, "Figure 1: Map")])
    (tmp_path / "02_post_processed" / f"{nfd}.json").write_text(json.dumps(doc))
    store = AnnotationStore(tmp_path / "03_manual_refined" / "annotations")
    store.update(nfc, "#/pictures/0", {"furniture": "logo", "note": "accent doc"})
    assert unicodedata.normalize("NFC", write_diff(tmp_path, log=lambda *_: None).read_text()).count(f"## {nfc}") == 1
    assert export_docling(tmp_path, log=lambda *_: None) == 1
    out = next((tmp_path / "03_manual_refined" / "docling").glob("*.json"))
    assert json.loads(out.read_text())["pictures"][0]["content_layer"] == "furniture"
