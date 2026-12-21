"""A document as rows, without a database."""

import copy
import json

import pytest

from src.pipeline.steps import Models, clean
from src.storage.rows import PICTURE_COLUMNS, TABLE_COLUMNS, TEXT_COLUMNS, picture_rows, positions, strip, table_rows, text_rows
from tests.test_captioning import H, W, make_doc
from tests.test_merging import cell
from tests.test_merging import data as table_data
from tests.test_pipeline import LOGO, MAP, report

BOX = (100, 700, 300, 500)
EMOJI = "\U0001f600"


def rows(doc: dict) -> dict[str, list[dict]]:
    """The rows of each table as dicts."""
    order = positions(doc)
    made = {"texts": (TEXT_COLUMNS, text_rows), "pictures": (PICTURE_COLUMNS, picture_rows), "tables": (TABLE_COLUMNS, table_rows)}
    return {name: [dict(zip(columns, row, strict=True)) for row in build(doc, order)] for name, (columns, build) in made.items()}


def tree(children: dict[str, list[str]]) -> dict:
    """A document with nothing but its tree: {ref: refs of its children}."""
    doc = {"body": {"self_ref": "#/body", "children": [{"$ref": r} for r in children["#/body"]]}}
    for ref, below in children.items():
        if ref != "#/body":
            doc.setdefault(ref.split("/")[1], []).append({"self_ref": ref, "children": [{"$ref": r} for r in below]})
    return doc


def one_table(cells: list[dict], **values) -> dict:
    doc = make_doc([], [], [(1, BOX, [])])
    doc["tables"][0]["data"] = {"table_cells": cells, **values}
    return rows(doc)["tables"][0]


# ---------- strip ----------


@pytest.mark.parametrize("value, expected", [
    ("a\x00b", "ab"), ("\ud800a\udfff", "a"), ("\ud83d", ""), (EMOJI, EMOJI), ("퟿", "퟿"), ("", ""),
    (float("nan"), None), (float("inf"), None), (float("-inf"), None), (0.1, 0.1), (3, 3), (True, True), (None, None),
    ({"k\x00": [{"\udc00x": "v\x00"}, float("nan")]}, {"k": [{"x": "v"}, None]}), (("a\x00", 1), ["a", 1]),
])  # fmt: skip
def test_strip(value, expected):
    before = copy.deepcopy(value)
    assert strip(value) == expected
    assert repr(value) == repr(before)  # nan isn't equal to itself


def test_strip_returns_a_copy():
    value = {"a": [1]}
    strip(value)["a"].append(2)
    assert value == {"a": [1]}


# ---------- reading position ----------


def test_groups_are_walked_through_without_a_number():
    doc = tree({
        "#/body": ["#/groups/0", "#/tables/0", "#/key_value_items/0", "#/form_items/0", "#/texts/0"],
        "#/groups/0": ["#/texts/2", "#/groups/1", "#/texts/1"],
        "#/groups/1": ["#/pictures/0"],
        "#/key_value_items/0": ["#/texts/3"], "#/form_items/0": ["#/texts/4"],
        "#/tables/0": [], "#/pictures/0": [], **{f"#/texts/{i}": [] for i in range(5)},
    })  # fmt: skip
    assert list(positions(doc).items()) == [
        ("#/texts/2", 0), ("#/pictures/0", 1), ("#/texts/1", 2), ("#/tables/0", 3), ("#/texts/3", 4), ("#/texts/4", 5), ("#/texts/0", 6),
    ]  # fmt: skip


def test_captions_come_right_after_their_picture_or_table():
    texts = [(1, BOX, "caption", "Figure 1"), (1, BOX, "caption", "Table 1"), (1, BOX, "text", "Words")]
    doc = make_doc([(1, BOX, [0])], texts, [(1, BOX, [1])])
    doc["body"]["children"] = [{"$ref": r} for r in ("#/texts/2", "#/pictures/0", "#/tables/0")]
    assert list(positions(doc)) == ["#/texts/2", "#/pictures/0", "#/texts/0", "#/tables/0", "#/texts/1"]


def test_captions_list_alone_does_not_put_a_text_into_the_tree():
    doc = make_doc([(1, BOX, [0])], [(1, BOX, "caption", "Figure 1")])
    doc["pictures"][0]["children"] = []
    out = rows(doc)
    assert out["pictures"][0]["caption"] == "Figure 1" and out["texts"][0]["position"] is None


def test_items_outside_the_body_have_no_position():
    doc = tree({
        "#/body": ["#/texts/1"], "#/texts/0": [], "#/texts/1": [], "#/groups/0": ["#/pictures/0"], "#/pictures/0": [], "#/tables/0": [],
    })  # fmt: skip
    doc["furniture"] = {"self_ref": "#/furniture", "children": [{"$ref": "#/texts/0"}]}
    out = rows(doc)
    assert [r["position"] for r in out["texts"]] == [None, 0]
    assert out["pictures"][0]["position"] is None and out["tables"][0]["position"] is None


def test_broken_tree():
    """A circle (also back to the body), an item in two places and a ref to nothing."""
    doc = tree({
        "#/body": ["#/groups/0", "#/texts/9", "#/texts/0", "#/texts/0", "#/texts/1"],
        "#/groups/0": ["#/texts/0", "#/groups/0", "#/body"],
        "#/texts/0": ["#/groups/0", "#/texts/0"], "#/texts/1": [],
    })  # fmt: skip
    assert positions(doc) == {"#/texts/0": 0, "#/texts/1": 1}


def test_5000_levels():
    deep = {f"#/groups/{i}": [f"#/groups/{i + 1}"] for i in range(5000)}
    doc = tree({"#/body": ["#/groups/0", "#/texts/1"], **deep, "#/groups/5000": ["#/texts/0"], "#/texts/0": [], "#/texts/1": []})
    assert positions(doc) == {"#/texts/0": 0, "#/texts/1": 1}


# ---------- page, box, caption ----------


@pytest.mark.parametrize("origin, top, bottom", [("BOTTOMLEFT", 600, 200), (None, 600, 200), ("TOPLEFT", 200, 600)])
def test_box_is_the_same_for_both_origins(origin, top, bottom):
    doc = make_doc([(1, BOX, [])], [])
    doc["pages"]["1"]["size"] = {"width": 400, "height": 800}
    bbox = {"l": 100, "t": top, "r": 300, "b": bottom, **({"coord_origin": origin} if origin else {})}
    doc["pictures"][0]["prov"][0]["bbox"] = bbox
    assert rows(doc)["pictures"][0]["box"] == [0.25, 0.25, 0.75, 0.75]


def change(doc: dict, what: str) -> None:
    prov, page = doc["pictures"][0]["prov"][0], doc["pages"]["1"]
    {
        "no bbox": lambda: prov.pop("bbox"), "no side": lambda: prov["bbox"].pop("t"), "nan": lambda: prov["bbox"].update(l=float("nan")),
        "no page": lambda: doc["pages"].clear(), "no pages": lambda: doc.pop("pages"), "no size": lambda: page.pop("size"),
        "no width": lambda: page["size"].pop("width"), "no height": lambda: page["size"].update(height=0),
    }[what]()  # fmt: skip


@pytest.mark.parametrize("what", ["no bbox", "no side", "nan", "no page", "no pages", "no size", "no width", "no height"])
def test_no_box_if_anything_is_missing(what):
    doc = make_doc([(1, BOX, [])], [])
    change(doc, what)
    row = rows(doc)["pictures"][0]
    assert row["box"] is None and row["page"] == 1


def test_page_and_box_are_of_the_first_prov():
    doc = make_doc([], [], [(2, BOX, [])], pages=(2, 3))
    alone = rows(doc)["tables"][0]
    doc["tables"][0]["prov"].append({"page_no": 3, "bbox": {"l": 0, "t": 9, "r": 9, "b": 0}})
    assert rows(doc)["tables"][0] == alone and alone["page"] == 2


@pytest.mark.parametrize("prov", [None, [], [{}], [{"page_no": None}], [{"page_no": "1"}], [{"page_no": 1.5}], [{"page_no": True}]])
def test_no_page(prov):
    doc = make_doc([(1, BOX, [])], [(1, BOX, "text", "Words")])
    doc["pictures"][0]["prov"] = doc["texts"][0]["prov"] = prov
    out = rows(doc)
    assert out["texts"][0]["page"] is None and (out["pictures"][0]["page"], out["pictures"][0]["box"]) == (None, None)


def test_caption_of_several_blocks():
    texts = [(1, BOX, "caption", "Map of the area"), (1, BOX, "caption", "Figure 1"), (1, BOX, "caption", "")]
    doc = make_doc([(1, BOX, [1, 2, 0]), (1, BOX, [])], texts)
    doc["pictures"][0]["captions"].append({"$ref": "#/texts/99"})
    assert [p["caption"] for p in rows(doc)["pictures"]] == ["Figure 1 Map of the area", ""]


# ---------- tables ----------


def test_cells_and_text():
    row = one_table(table_data([["Hole", "From"], ["DH-1", "0"]])["table_cells"], num_rows=2, num_cols=2)
    assert (row["num_rows"], row["num_cols"], row["text"]) == (2, 2, "Hole | From\nDH-1 | 0")
    assert row["cells"][1] == {"row": 0, "col": 1, "row_span": 1, "col_span": 1, "header": True, "text": "From"}
    assert [c["header"] for c in row["cells"]] == [True, True, False, False]


def test_spanning_cells_are_in_the_text_once():
    wide, tall = {**cell(0, 1, "Grade", True), "col_span": 2}, {**cell(0, 0, "Hole", True), "row_span": 2}
    row = one_table([wide, cell(1, 2, "Ag"), cell(1, 1, "Au"), tall, cell(2, 0, "DH-1"), cell(2, 2, "2"), cell(2, 1, "1")])
    assert row["text"] == "Hole | Grade\nAu | Ag\nDH-1 | 1 | 2"  # by row and column, not in the order of the cells
    assert [(c["text"], c["row_span"], c["col_span"]) for c in row["cells"][:4:3]] == [("Grade", 1, 2), ("Hole", 2, 1)]


def test_rows_in_the_text_are_lines():
    row = one_table([cell(0, 0, "Depth\n(m)"), cell(0, 1, ""), cell(0, 2, "Au"), {**cell(1, 0, "tall"), "row_span": 2}, cell(3, 0, "end")])
    assert row["text"] == "Depth (m) |  | Au\ntall\nend"  # an empty cell keeps its place; no cell starts in row 2
    assert row["cells"][0]["text"] == "Depth\n(m)"


@pytest.mark.parametrize("data", [None, {}, {"table_cells": None}, {"table_cells": []}])
def test_table_without_cells(data):
    doc = make_doc([], [], [(1, BOX, [])])
    doc["tables"][0]["data"] = data
    row = rows(doc)["tables"][0]
    assert (row["num_rows"], row["num_cols"], row["cells"], row["text"]) == (None, None, [], "")


# ---------- whole documents ----------


def test_missing_keys():
    table = {"self_ref": "#/tables/0", "data": {"table_cells": [{}]}}
    doc = {"texts": [{"self_ref": "#/texts/0"}], "pictures": [{"self_ref": "#/pictures/0"}], "tables": [table]}
    nothing = {"page": None, "position": None, "content_layer": None, "label": None}
    blank = {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "header": False, "text": ""}
    no_data = {"num_rows": None, "num_cols": None, "cells": [blank], "text": ""}
    assert rows(doc) == {
        "texts": [{"ref": "#/texts/0", **nothing, "text": ""}],
        "pictures": [{"ref": "#/pictures/0", **nothing, "caption": "", "box": None}],
        "tables": [{"ref": "#/tables/0", **nothing, "caption": "", "box": None, **no_data}],
    }
    assert rows({}) == {"texts": [], "pictures": [], "tables": []}


def test_characters_that_postgresql_refuses():
    bad = f"a\x00b\ud800 {EMOJI}"
    good = f"ab {EMOJI}"
    doc = make_doc([(1, BOX, [0])], [(1, BOX, "caption", bad)], [(1, BOX, [])])
    doc["tables"][0].update(label="ta\x00ble", data=table_data([[bad]]), captions=[{"$ref": "#/texts/0"}])
    before = copy.deepcopy(doc)
    out = rows(doc)
    assert out["texts"][0]["text"] == out["pictures"][0]["caption"] == good
    table = out["tables"][0]
    assert (table["label"], table["caption"], table["text"], table["cells"][0]["text"]) == ("table", good, good, good)
    assert doc == before


def test_a_bad_character_in_a_ref_does_not_lose_the_position():
    out = rows(tree({"#/body": ["#/texts/\x000"], "#/texts/\x000": []}))
    assert (out["texts"][0]["ref"], out["texts"][0]["position"]) == ("#/texts/0", 0)


def test_cleaned_report():
    doc, _ = clean(report(), Models.load())
    before = copy.deepcopy(doc)
    out = rows(doc)
    assert doc == before
    # every logo is furniture and has no caption, the map has the one that was linked to the logo
    assert [(p["page"], p["content_layer"], p["caption"]) for p in out["pictures"]] == [
        *((page, "furniture", "") for page in range(1, 7)), (3, "body", "Figure 1: Property map"),
    ]  # fmt: skip
    for picture, (left, top, right, bottom) in ((out["pictures"][0], LOGO), (out["pictures"][6], MAP)):
        assert picture["box"] == pytest.approx([left / W, 1 - top / H, right / W, 1 - bottom / H])
    # the drill holes are one table, at the place where it starts, without the repeated header
    assert [(t["page"], t["label"]) for t in out["tables"]] == [(1, "document_index"), (2, "document_index"), (4, "table"), (6, "table")]
    joined = out["tables"][2]
    assert joined["text"] == "Hole | From | To\nDH-1 | 0 | 5\nDH-2 | 5 | 9\nDH-3 | 9 | 12"
    assert (joined["num_rows"], joined["num_cols"], joined["caption"]) == (4, 3, "Table 1: Drill holes")
    # all of it in reading order
    in_order = sorted((r for kind in out.values() for r in kind), key=lambda r: r["position"])
    assert [r["position"] for r in in_order] == list(range(len(in_order)))
    assert [r["ref"].removeprefix("#/") for r in in_order] == [
        "pictures/0", "tables/0", "pictures/1", "tables/1", "pictures/2", "pictures/6", "texts/0", "texts/3", "pictures/3", "tables/2",
        "texts/1", "pictures/4", "pictures/5", "tables/3", "texts/2",
    ]  # fmt: skip


def test_no_image_in_any_row():
    doc = report()
    assert "data:image" in json.dumps(doc)
    printed = json.dumps(rows(doc))
    assert "data:image" not in printed and "base64" not in printed
