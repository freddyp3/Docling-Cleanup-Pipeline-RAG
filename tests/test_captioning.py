import copy
import json
from pathlib import Path

import pytest

from src.captioning.__main__ import run
from src.captioning.assign import (
    Box,
    Options,
    Pic,
    Unit,
    apply_captions,
    assign,
    correct,
    fits,
    tree_problems,
    is_body_mention,
    is_figure_pattern,
    is_table_caption,
)

W, H = 612.0, 792.0


# ---------- helpers: a hand-made DoclingDocument ----------


def bbox(l, t, r, b):
    return {"l": l, "t": t, "r": r, "b": b, "coord_origin": "BOTTOMLEFT"}


def make_doc(pictures, texts, tables=(), pages=(1,)):
    """pictures: [(page, (l,t,r,b), [caption idx])]; texts: [(page, (l,t,r,b), label, text)];
    tables: [(page, (l,t,r,b), [caption idx])]."""
    doc = {
        "schema_name": "DoclingDocument",
        "body": {"self_ref": "#/body", "children": []},
        "groups": [],
        "texts": [],
        "pictures": [],
        "tables": [],
        "pages": {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in pages},
    }
    for i, (page, box, label, text) in enumerate(texts):
        doc["texts"].append({
            "self_ref": f"#/texts/{i}", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
            "label": label, "prov": [{"page_no": page, "bbox": bbox(*box), "charspan": [0, len(text)]}],
            "orig": text, "text": text,
        })
        doc["body"]["children"].append({"$ref": f"#/texts/{i}"})
    for kind, items in (("pictures", pictures), ("tables", tables)):
        for i, (page, box, caps) in enumerate(items):
            ref = f"#/{kind}/{i}"
            doc[kind].append({
                "self_ref": ref, "parent": {"$ref": "#/body"}, "children": [{"$ref": f"#/texts/{c}"} for c in caps],
                "content_layer": "body", "label": "picture" if kind == "pictures" else "table",
                "prov": [{"page_no": page, "bbox": bbox(*box), "charspan": [0, 0]}],
                "captions": [{"$ref": f"#/texts/{c}"} for c in caps], "references": [], "footnotes": [],
            })
            for c in caps:
                doc["texts"][c]["parent"] = {"$ref": ref}
                doc["body"]["children"].remove({"$ref": f"#/texts/{c}"})
    return doc


def caps(doc):
    return {p["self_ref"]: [c["$ref"] for c in p["captions"]] for p in doc["pictures"]}


# ---------- patterns ----------


@pytest.mark.parametrize("text", ["FIGURE 8.1", "Fig. 3", "Photo 1: Core shack", "Figure 7-1: Location map",
                                  "Figure A-2 Geology", "Plate 4 Outcrop", "Map 2 - Claims"])
def test_figure_pattern_accepted(text):
    assert is_figure_pattern(text)
    assert not is_body_mention(text)


@pytest.mark.parametrize("text", ["In Figure 7-7, the dark green tuff layer provides an example",
                                  "Figure 16-19 summarizes the results of the program",
                                  "Figure 11.3, below, presents the comparison",
                                  "Figure 4.1 is a mineral tenure map", "See Figure 3 for details"])
def test_body_mentions_rejected(text):
    assert is_body_mention(text)


def test_not_figure_pattern():
    assert not is_figure_pattern("Geology of the property")
    assert not is_figure_pattern("Table 9-3. Surveyed drill holes")
    assert is_table_caption("Table 9-3. Surveyed drill holes")
    assert is_table_caption("TABLE 14.1 Resources")


def test_body_mention_not_assigned():
    doc = make_doc(
        pictures=[(1, (100, 600, 500, 300), [])],
        texts=[(1, (100, 290, 500, 280), "text", "Figure 16-19 summarizes the drill results")],
    )
    assert caps(correct(doc)[0]) == {"#/pictures/0": []}
    assert caps(correct(doc, Options(body_filter=False))[0]) == {"#/pictures/0": ["#/texts/0"]}


# ---------- tables ----------


def test_table_captions_never_assigned_to_pictures():
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 500), [])],
        texts=[
            (1, (100, 490, 400, 480), "caption", "Table 3: Assays"),  # "Table N" right under the picture
            (1, (100, 300, 400, 290), "caption", "Summary of drill holes"),  # linked to the table
        ],
        tables=[(1, (100, 470, 500, 305), [1])],
    )
    out, _ = correct(doc)
    assert caps(out) == {"#/pictures/0": []}
    assert out["tables"] == doc["tables"]


# ---------- proximity ----------


def pic(l, t, r, b):
    return Pic("#/pictures/0", 1, Box(l, t, r, b))


def unit(l, t, r, b, page=1):
    return Unit(["#/texts/0"], page, Box(l, t, r, b), True)


def test_fits_below_and_above():
    p = pic(100, 600, 500, 300)
    assert fits(p, unit(150, 290, 450, 280), Options()) == ("below", 10)
    assert fits(p, unit(150, 620, 450, 610), Options()) == ("above", 10)


def test_fits_gap_limit():
    p = pic(100, 600, 500, 300)
    opt = Options(max_gap=36)
    assert fits(p, unit(150, 265, 450, 255), opt) == ("below", 35)
    assert fits(p, unit(150, 260, 450, 250), opt) is None  # 40 pt below
    assert fits(p, unit(150, 650, 450, 640), opt) is None  # 40 pt above


def test_fits_needs_horizontal_overlap_and_same_page():
    p = pic(100, 600, 300, 300)
    assert fits(p, unit(320, 290, 500, 280), Options()) is None  # beside, no overlap
    assert fits(p, unit(250, 290, 500, 280), Options()) is None  # overlaps 50 of the narrower 200 pt: 0.25 < 0.3
    assert fits(p, unit(220, 290, 500, 280), Options()) is not None  # 80 of 200 pt: 0.4
    assert fits(p, unit(150, 290, 250, 280, page=2), Options()) is None


def test_nearest_caption_wins_and_each_caption_used_once():
    # two pictures stacked, a caption under each; the middle caption is 8 pt under the top picture
    # and 20 pt over the bottom one
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 500), []), (1, (100, 470, 500, 250), [])],
        texts=[
            (1, (150, 492, 450, 482), "caption", "Figure 1: Top"),
            (1, (150, 242, 450, 232), "caption", "Figure 2: Bottom"),
        ],
    )
    assert caps(correct(doc)[0]) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/1"]}


def test_two_block_caption_joined():
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 400), [])],
        texts=[
            (1, (100, 730, 160, 720), "page_header", "FIGURE 8.1"),
            (1, (180, 730, 480, 720), "page_header", "IDEALIZED ZONING PATTERN"),
        ],
    )
    assert caps(correct(doc)[0]) == {"#/pictures/0": ["#/texts/0", "#/texts/1"]}
    assert caps(correct(doc, Options(join_two_block=False))[0]) == {"#/pictures/0": ["#/texts/0"]}


def test_notes_between_picture_and_caption_skipped():
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 400), [])],
        texts=[
            (1, (100, 395, 500, 365), "text", "Notes: hanging wall sediments, box 98-100"),
            (1, (100, 360, 300, 352), "text", "Source: Company (2023)"),
            (1, (100, 345, 400, 335), "caption", "Photo 1: Altered sediments"),
        ],
    )
    assert caps(correct(doc)[0]) == {"#/pictures/0": ["#/texts/2"]}
    assert caps(correct(doc, Options(skip_notes=False, fallback="none"))[0]) == {"#/pictures/0": []}


def test_fallback_keeps_input_caption():
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 400), [0])],
        texts=[(1, (100, 200, 400, 190), "text", "Far away text")],
    )
    assert caps(correct(doc)[0]) == {"#/pictures/0": ["#/texts/0"]}
    assert caps(correct(doc, Options(fallback="none"))[0]) == {"#/pictures/0": []}


# ---------- output writer ----------


def sample_doc():
    return make_doc(
        pictures=[(1, (100, 700, 500, 500), [1]), (1, (100, 470, 500, 250), [])],
        texts=[
            (1, (150, 492, 450, 482), "caption", "Figure 1: Top"),
            (1, (150, 242, 450, 232), "caption", "Figure 2: Bottom"),  # wrongly linked to picture 0 in the input
        ],
    )


def test_identity_round_trip():
    doc = sample_doc()
    out, _ = correct(doc, Options(identity=True))
    assert out == doc


def test_apply_captions_keeps_text_ids_and_content():
    doc = sample_doc()
    before = copy.deepcopy(doc)
    out, res = correct(doc)
    assert doc == before  # input not modified
    assert caps(out) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/1"]}
    assert [t["self_ref"] for t in out["texts"]] == [t["self_ref"] for t in doc["texts"]]
    assert [t["text"] for t in out["texts"]] == [t["text"] for t in doc["texts"]]
    assert [t["parent"]["$ref"] for t in out["texts"]] == ["#/pictures/0", "#/pictures/1"]
    assert out["pictures"][0]["children"] == [{"$ref": "#/texts/0"}]
    assert out["pictures"][1]["children"] == [{"$ref": "#/texts/1"}]
    assert out["body"]["children"] == []
    assert tree_problems(out) == []
    # only captions, text parents and children lists changed
    for key in doc:
        if key not in ("pictures", "texts", "body"):
            assert out[key] == doc[key]
    skip = ("captions", "children")
    for a, b in zip(out["pictures"], doc["pictures"]):
        assert {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}
    for a, b in zip(out["texts"], doc["texts"]):
        assert {k: v for k, v in a.items() if k != "parent"} == {k: v for k, v in b.items() if k != "parent"}


def test_unlinked_caption_moves_next_to_its_picture():
    # texts/0 is linked to picture 0 in the input; nothing links it in the output
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 500), [0]), (1, (100, 400, 500, 200), [])],
        texts=[(1, (150, 100, 450, 90), "text", "Far away text"), (1, (150, 80, 450, 70), "text", "Other")],
    )
    doc["body"]["children"] = [{"$ref": "#/texts/1"}, {"$ref": "#/pictures/0"}, {"$ref": "#/pictures/1"}]
    assert tree_problems(doc) == []
    out = apply_captions(doc, {"#/pictures/0": []})
    assert out["texts"][0]["parent"] == {"$ref": "#/body"}
    assert out["pictures"][0]["children"] == []
    assert out["body"]["children"] == [
        {"$ref": "#/texts/1"}, {"$ref": "#/pictures/0"}, {"$ref": "#/texts/0"}, {"$ref": "#/pictures/1"}
    ]
    assert out["texts"][1]["parent"] == {"$ref": "#/body"}  # untouched block keeps its parent
    assert tree_problems(out) == []


def test_caption_moves_from_group_to_picture_and_shared_caption_has_one_parent():
    doc = make_doc(
        pictures=[(1, (100, 700, 300, 500), []), (1, (310, 700, 500, 500), [])],
        texts=[(1, (150, 490, 450, 480), "caption", "Figure 1: Two photos")],
    )
    doc["groups"] = [{"self_ref": "#/groups/0", "parent": {"$ref": "#/body"}, "children": [{"$ref": "#/texts/0"}]}]
    doc["body"]["children"] = [{"$ref": "#/groups/0"}, {"$ref": "#/pictures/0"}, {"$ref": "#/pictures/1"}]
    doc["texts"][0]["parent"] = {"$ref": "#/groups/0"}
    assert tree_problems(doc) == []
    out = apply_captions(doc, {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/0"]})
    assert out["texts"][0]["parent"] == {"$ref": "#/pictures/0"}
    assert out["groups"][0]["children"] == []
    assert out["pictures"][0]["children"] == [{"$ref": "#/texts/0"}]
    assert out["pictures"][1]["children"] == []
    assert tree_problems(out) == []


def test_tree_problems_detects_mismatch():
    doc = sample_doc()
    doc["texts"][0]["parent"] = {"$ref": "#/pictures/1"}  # body still lists it
    assert tree_problems(doc)


def test_cli_round_trip(tmp_path: Path):
    data = tmp_path / "data"
    (data / "01_raw_docling").mkdir(parents=True)
    doc = sample_doc()
    (data / "01_raw_docling" / "doc_a.json").write_text(json.dumps(doc))
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": ["doc_a"], "test": []}))

    run(data, "dev", "01_raw_docling", "identity", splits, Options(identity=True), log=lambda *a: None)
    assert json.loads((data / "identity" / "doc_a.json").read_text()) == doc

    stats = run(data, "dev", "01_raw_docling", "05_caption_v1", splits, Options(), log=lambda *a: None)
    out = json.loads((data / "05_caption_v1" / "doc_a.json").read_text())
    assert caps(out) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/1"]}
    assert stats["changed_vs_input"] == 2


def test_assign_result_covers_every_picture():
    doc = sample_doc()
    res = assign(doc)
    assert set(res.captions) == {p["self_ref"] for p in doc["pictures"]}
