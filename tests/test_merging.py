import json

import pytest

from src.benchmark.tables import GtDoc, predicted_groups, score_doc, table_boxes
from src.merging.apply import merge_chains
from src.merging.features import DocIndex, header_words, pair_features, table_number
from src.merging.lot import ListOfTables, pair_lot
from src.merging.model import chains_from, decide, fit, pair_scores, predict

H, W = 800.0, 600.0


def prov(page, top, bottom, left=50, right=550):
    return {"page_no": page, "bbox": {"l": left, "t": H - top, "r": right, "b": H - bottom, "coord_origin": "BOTTOMLEFT"}}


def cell(r, c, text, header=False):
    return {"bbox": None, "row_span": 1, "col_span": 1, "start_row_offset_idx": r, "end_row_offset_idx": r + 1,
            "start_col_offset_idx": c, "end_col_offset_idx": c + 1, "text": text, "column_header": header,
            "row_header": False, "row_section": False, "fillable": False}


def data(rows, header_rows=1):
    cells = [[cell(i, j, t, i < header_rows) for j, t in enumerate(r)] for i, r in enumerate(rows)]
    return {"table_cells": [c for r in cells for c in r], "num_rows": len(rows), "num_cols": len(rows[0]) if rows else 0,
            "grid": cells}


def table(i, p, rows, header_rows=1, captions=(), children=()):
    return {"self_ref": f"#/tables/{i}", "parent": {"$ref": "#/body"}, "label": "table", "content_layer": "body",
            "prov": [p], "data": data(rows, header_rows), "captions": [{"$ref": c} for c in captions],
            "children": [{"$ref": c} for c in children], "footnotes": [], "references": []}


def text(i, page, s, label="text", top=10, bottom=20, parent="#/body"):
    return {"self_ref": f"#/texts/{i}", "parent": {"$ref": parent}, "label": label, "content_layer": "body",
            "prov": [prov(page, top, bottom)], "children": [], "text": s}


def document(tables, texts, order, pages=4):
    return {"body": {"self_ref": "#/body", "children": [{"$ref": r} for r in order]}, "texts": texts, "tables": tables,
            "pictures": [], "groups": [], "key_value_items": [], "form_items": [],
            "pages": {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in range(1, pages + 1)}}


HDR = ["Hole", "From", "To"]


def two_page_doc(b_rows, b_header=1, between=(), b_caption=None):
    """t0 on p1 (bottom of the page, caption Table 4-1 as its child), t1 on p2 (top)."""
    texts = [text(0, 1, "Table 4-1: Drill holes", "caption", 80, 90, parent="#/tables/0")]
    t1_caps = []
    for k, (lab, s) in enumerate(between, start=1):
        texts.append(text(k, 1, s, lab, 750, 760))
    if b_caption:
        texts.append(text(9, 2, b_caption, "caption", 30, 40, parent="#/tables/1"))
        t1_caps = ["#/texts/9"]
    t0 = table(0, prov(1, 100, 720), [HDR, ["DH-1", "0", "5"], ["DH-2", "5", "9"]], captions=["#/texts/0"], children=["#/texts/0"])
    t1 = table(1, prov(2, 60, 400), b_rows, b_header, captions=t1_caps, children=t1_caps)
    order = ["#/tables/0", *(f"#/texts/{k}" for k in range(1, len(between) + 1)), "#/tables/1"]
    return document([t0, t1], texts, order)


# ---------- titles ----------


@pytest.mark.parametrize("s,n", [
    ("Table 14-2: Drill holes", "14-2"), ("TABLE 10.1 SUMMARY", "10-1"), ("Table A-1 Claims", "a-1"),
    ("TABLE APPENDIX H.1 CLAIMS", "h-1"), ("Table 1--6: Physicals", "1-6"), ("Table 10. Results", "10"),
    ("Table name and owner", None), ("Table summary", None), ("Drill holes", None),
])  # fmt: skip
def test_table_number(s, n):
    assert table_number(s) == n


def test_b_does_not_take_a_caption():
    # A's caption follows A in reading order, so it is one of the 2 items before B: it must not become B's title
    ix = DocIndex(two_page_doc([HDR, ["DH-3", "9", "12"]]))
    assert ix.title("#/tables/0")[0] == "4-1"
    assert ix.title("#/tables/1") == (None, None)


def test_title_in_first_grid_row():
    ix = DocIndex(two_page_doc([["TABLE 4.2 Assays", "TABLE 4.2 Assays", "TABLE 4.2 Assays"], HDR, ["x", "1", "2"]], b_header=2))
    assert ix.title("#/tables/1")[0] == "4-2"


# ---------- features ----------


def test_continuation_features():
    f = pair_features(DocIndex(two_page_doc([HDR, ["DH-3", "9", "12"]])), "#/tables/0", "#/tables/1")
    assert (f["num_same"], f["num_diff"], f["num_b_only"]) == (0, 0, 0)  # B untitled
    assert f["hdr_match"] == 1 and f["hdr_mismatch"] == 0
    assert f["col_ratio"] == 1.0 and f["any_empty"] == 0 and f["aligned"] == 1
    assert f["n_between"] == 0  # A's own caption is not "between"
    assert f["space_below_a"] == pytest.approx(0.1) and f["space_above_b"] == pytest.approx(60 / 800)


def test_new_table_features():
    doc = two_page_doc([["Sample", "Au", "Ag", "Cu"], ["S1", "1", "2", "3"]], b_caption="Table 4-2: Assays",
                       between=[("section_header", "5 Geology"), ("text", "x" * 200)])
    f = pair_features(DocIndex(doc), "#/tables/0", "#/tables/1")
    assert f["num_diff"] == 1 and f["hdr_mismatch"] == 1 and f["col_ratio"] == 0.75
    assert f["heading_between"] == 1 and f["paragraph_between"] == 1 and f["n_between"] == 2


def test_header_words_join_cells():
    a = {"data": data([["Year Company", "Work"], ["2001", "x"]])}
    b = {"data": data([["Year", "Company", "Work"], ["2002", "y", "z"]])}
    assert header_words(a) == header_words(b) == ["year", "company", "work"]


def test_empty_table():
    doc = two_page_doc([])
    f = pair_features(DocIndex(doc), "#/tables/0", "#/tables/1")
    assert f["any_empty"] == 1 and f["hdr_match"] == f["hdr_mismatch"] == 0 and f["col_ratio"] == 0.0


# ---------- list of tables ----------


def lot(entries, has_pages=True):
    return ListOfTables({"has_page_numbers": has_pages, "entries": entries})


def test_lot_b_is_new_matches_title_when_number_differs():
    doc = two_page_doc([["Sample", "Au"], ["S1", "1"]], b_caption="Table 4-3: Gold assay results")
    entries = [{"number": "4-1", "title": "Drill holes", "pdf_page": 1},
               {"number": "4-2", "title": "Gold assay results", "pdf_page": 2}]  # list numbers it 4-2
    f = pair_lot(DocIndex(doc), lot(entries), "#/tables/0", "#/tables/1", 1, 2)
    assert f["lot_b_is_new"] == 1 and f["lot_rule"] == "separate"


def test_lot_new_not_b_and_no_new():
    doc = two_page_doc([HDR, ["DH-3", "9", "12"]])
    ix = DocIndex(doc)
    f = pair_lot(ix, lot([{"number": "4-1", "title": "Drill holes", "pdf_page": 1},
                          {"number": "4-2", "title": "Assays", "pdf_page": 2}]), "#/tables/0", "#/tables/1", 1, 2)
    assert f["lot_new_not_b"] == 1 and f["lot_rule"] == ""  # edge case: the rule abstains
    f = pair_lot(ix, lot([{"number": "4-1", "title": "Drill holes", "pdf_page": 1}]), "#/tables/0", "#/tables/1", 1, 2)
    assert f["lot_no_new"] == 1 and f["lot_rule"] == "merge"
    f = pair_lot(ix, lot([{"number": "4-1", "title": "Drill holes", "pdf_page": None}], has_pages=False),
                 "#/tables/0", "#/tables/1", 1, 2)
    assert f["lot_unknown"] == 1 and f["lot_rule"] == ""


# ---------- merging the JSON ----------


def three_table_doc():
    doc = two_page_doc([HDR, ["DH-3", "9", "12"], ["DH-4", "12", "20", "extra"][:3]])
    doc["tables"].append(table(2, prov(3, 100, 300), [["A", "B"], ["1", "2"]]))
    doc["body"]["children"].append({"$ref": "#/tables/2"})
    doc["texts"].append(text(5, 3, "see", parent="#/tables/2"))
    doc["tables"][2]["children"] = [{"$ref": "#/texts/5"}]
    return doc


def test_merge_chains_joins_rows_and_renumbers():
    doc = three_table_doc()
    out = merge_chains(doc, [["#/tables/0", "#/tables/1"]])
    assert len(out["tables"]) == 2
    m = out["tables"][0]
    assert [p["page_no"] for p in m["prov"]] == [1, 2]
    assert m["data"]["num_rows"] == 5  # 3 + 2: B's repeated header dropped
    assert [r[0]["text"] for r in m["data"]["grid"]] == ["Hole", "DH-1", "DH-2", "DH-3", "DH-4"]
    assert [r[0]["start_row_offset_idx"] for r in m["data"]["grid"]] == [0, 1, 2, 3, 4]
    assert out["tables"][1]["self_ref"] == "#/tables/1"  # old t2 renumbered
    assert [c["$ref"] for c in out["body"]["children"]] == ["#/tables/0", "#/tables/1"]
    assert out["texts"][-1]["parent"] == {"$ref": "#/tables/1"}  # t2's child follows the renumbering
    assert doc["tables"][0]["data"]["num_rows"] == 3  # input untouched


def test_merge_keeps_header_when_different_and_pads_columns():
    doc = two_page_doc([["DH-3", "9", "12", "note"], ["DH-4", "12", "20", ""]], b_header=0)
    m = merge_chains(doc, [["#/tables/0", "#/tables/1"]])["tables"][0]
    assert m["data"]["num_rows"] == 5 and m["data"]["num_cols"] == 4
    assert all(len(r) == 4 for r in m["data"]["grid"])


def test_benchmark_reads_merged_output():
    doc = three_table_doc()
    out = merge_chains(doc, [["#/tables/0", "#/tables/1"]])
    base = table_boxes(doc)
    groups = predicted_groups(out, base, "test")
    assert groups == [["#/tables/0", "#/tables/1"]]
    truth = GtDoc({("#/tables/0", "#/tables/1")}, 2, base)
    c, _ = score_doc(truth, groups)
    assert (c.tp, c.fp, c.fn, c.chains_exact) == (1, 0, 0, 1)


def test_no_chains_is_identity():
    doc = three_table_doc()
    assert merge_chains(doc, []) == json.loads(json.dumps(doc))


# ---------- model ----------


def test_decide():
    th = {"merge_min": 0.6, "keep_below": 0.3}
    assert decide(0.7, "", "base", th) == ("merge", "model")
    assert decide(0.5, "", "base", th) == ("pass_on", "pass_on")
    assert decide(0.1, "", "base", th) == ("separate", "model")
    assert decide(0.1, "merge", "rule", th) == ("merge", "rule")
    assert decide(0.1, "merge", "base", th) == ("separate", "model")  # only the rule variant uses the rule


def test_chains_from_joins_consecutive_merges():
    preds = [{"doc": "d", "a": "#/tables/0", "b": "#/tables/1", "decision": "merge"},
             {"doc": "d", "a": "#/tables/1", "b": "#/tables/2", "decision": "merge"},
             {"doc": "d", "a": "#/tables/2", "b": "#/tables/3", "decision": "separate"},
             {"doc": "d", "a": "#/tables/3", "b": "#/tables/4", "decision": "merge"}]
    assert chains_from(preds) == {"d": [["#/tables/0", "#/tables/1", "#/tables/2"], ["#/tables/3", "#/tables/4"]]}


def test_fit_predict_separates_obvious_cases():
    from src.merging.features import BASE_FEATURES

    def row(merge):
        r = {f: 0 for f in BASE_FEATURES}
        r.update(paragraph_between=int(not merge), n_between=0 if merge else 5, space_below_a=0.1 if merge else 0.5,
                 aligned=1, hdr_match=int(merge), col_ratio=1.0)
        return {**r, "label": merge, "lot_rule": ""}
    rows = [row(True)] * 20 + [row(False)] * 20
    m = fit(rows, "base", ["d"])
    preds = predict(m, rows)
    s = pair_scores(preds)
    assert s["f1"] == 1.0
    assert preds[0]["evidence_same"] > 0 and preds[-1]["evidence_diff"] > 0
    assert m.to_json()["name"] == "merge_v1"


def test_evidence_adds_up_to_the_logit_and_absent_features_count_zero():
    import math

    from src.merging.features import BASE_FEATURES

    rows = []
    for k in range(40):
        r = {f: 0 for f in BASE_FEATURES}
        merge = k % 2 == 0
        r.update(paragraph_between=int(not merge), num_diff=int(not merge and k % 4 == 1), n_between=k % 7,
                 space_below_a=0.1 + 0.01 * k, aligned=1, hdr_match=int(merge), col_ratio=1.0)
        rows.append({**r, "label": merge, "lot_rule": ""})
    m = fit(rows, "base", ["d"])
    p = predict(m, rows)
    for r, q in zip(rows, p):
        logit = math.log(q["p_merge"] / (1 - q["p_merge"])) if 0 < q["p_merge"] < 1 else None
        if logit is not None and abs(logit) < 8:
            assert m.baseline + q["evidence_same"] - q["evidence_diff"] == pytest.approx(logit, abs=0.01)
        if not r["num_diff"]:
            assert "num_diff" not in q["top_same"] + q["top_diff"]
    assert "baseline" in m.to_json() and type(m).from_json(json.loads(json.dumps(m.to_json()))).coef == m.coef
