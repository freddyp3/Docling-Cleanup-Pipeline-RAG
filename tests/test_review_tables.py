import json
from pathlib import Path

import pytest

from src.review_tool.server import ReviewState

H = 792.0


def tprov(page: int, top: float, bottom: float) -> dict:
    return {"page_no": page, "bbox": {"l": 50, "t": H - top, "r": 550, "b": H - bottom, "coord_origin": "BOTTOMLEFT"}}


def table(i: int, page: int, top: float, bottom: float, cells=("x",)) -> dict:
    grid = [[{"text": c} for c in cells]]
    return {"self_ref": f"#/tables/{i}", "label": "table", "content_layer": "body", "prov": [tprov(page, top, bottom)],
            "children": [], "captions": [], "data": {"num_rows": 1, "num_cols": len(cells), "grid": grid}}


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """One doc, three tables on pages 1-3: pairs t0->t1 and t1->t2, a heading between t1 and t2."""
    tables = [table(0, 1, 500, 780, ("Hole", "From")), table(1, 2, 40, 780), table(2, 3, 300, 400)]
    texts = [{"self_ref": "#/texts/0", "label": "section_header", "text": "Table 2", "content_layer": "body",
              "children": [], "prov": [tprov(3, 250, 280)]}]
    doc = {
        "body": {"children": [{"$ref": r} for r in ("#/tables/0", "#/tables/1", "#/texts/0", "#/tables/2")]},
        "texts": texts, "tables": tables, "pictures": [], "groups": [],
        "pages": {str(p): {"size": {"width": 612.0, "height": H}, "page_no": p} for p in (1, 2, 3)},
    }
    for stage in ("01_raw_docling", "02_post_processed"):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / "d1.json").write_text(json.dumps(doc))
    gt = tmp_path / "03_manual_refined" / "tables"
    gt.mkdir(parents=True)
    pairs = [{"a": "#/tables/0", "b": "#/tables/1", "page_a": 1, "page_b": 2, "merge": None,
              "suggestion": {"merge": True, "sure": True, "why": "header repeats", "source": "claude"}}]
    (gt / "d1.json").write_text(json.dumps({"doc": "d1", "base": "02_post_processed", "pairs": pairs}))
    (tmp_path / "splits.json").write_text(json.dumps({"dev": [], "test": ["d1"]}))
    return tmp_path


def state(data_dir: Path) -> ReviewState:
    return ReviewState(data_dir, max_distance=5, log=lambda *_: None, splits=data_dir / "splits.json")


def saved(data_dir: Path) -> list[dict]:
    return json.loads((data_dir / "03_manual_refined" / "tables" / "d1.json").read_text())["pairs"]


def test_pairs_and_detail(data_dir):
    s = state(data_dir)
    pairs = s.tables.pairs()
    assert [(p["a"], p["b"]) for p in pairs] == [("#/tables/0", "#/tables/1"), ("#/tables/1", "#/tables/2")]
    assert pairs[0]["split"] == "test" and pairs[0]["suggestion"]["merge"] is True and pairs[0]["merge"] is None
    d = s.tables.detail("d1", 1)
    assert d["between"] == [{"label": "section_header", "text": "Table 2"}]
    assert d["A"]["provs"][0]["page"] == 2 and d["B"]["cols"] == 1
    assert s.tables.detail("d1", 0)["A"]["first"] == [["Hole", "From"]]
    assert s.summary()["tables"] == {"pairs": 2, "decided": 0}


def test_decide_saves_and_keeps_suggestion(data_dir):
    s = state(data_dir)
    s.update_table_pair("d1", 0, {"merge": True})
    s.update_table_pair("d1", 1, {"merge": False, "note": "new table number"})
    rows = saved(data_dir)
    assert rows[0]["merge"] is True and rows[0]["source"] == "manual" and rows[0]["suggestion"]["why"] == "header repeats"
    assert rows[1]["merge"] is False and rows[1]["note"] == "new table number"
    assert s.summary()["tables"]["decided"] == 2
    # a restart reads the decisions back
    assert [p["merge"] for p in state(data_dir).tables.pairs()] == [True, False]


def test_undo_restores_previous_pair(data_dir):
    s = state(data_dir)
    s.update_table_pair("d1", 0, {"merge": True})
    s.update_table_pair("d1", 0, {"merge": False})
    undone = s.undo()
    assert undone["kind"] == "table" and undone["focus"] == ["d1", 0]
    assert saved(data_dir)[0]["merge"] is True
    s.undo()
    row = saved(data_dir)[0]
    assert row["merge"] is None and "source" not in row and row["suggestion"]["merge"] is True
    s.undo()
    assert saved(data_dir)[1]["merge"] is None and "source" not in saved(data_dir)[1]  # pair 2 written, never decided


def test_bad_fields_rejected(data_dir):
    s = state(data_dir)
    with pytest.raises(ValueError):
        s.update_table_pair("d1", 0, {"merge": "yes"})
    with pytest.raises(ValueError):
        s.update_table_pair("d1", 0, {"furniture": "logo"})
