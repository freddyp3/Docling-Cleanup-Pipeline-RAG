"""The side-by-side view (python -m src.merging view) on small made-up documents."""

import json
import sys

import pytest

from src.merging.__main__ import main, page_range
from src.merging.apply import merge_chains
from src.merging.view import build, row_cells, short_name, shown_cols
from tests.test_merging import HDR, cell, document, prov, table, text

DOC = "000000001_Test_Corp._Test_Corp._(000000001)_01012025_120000"


def long_doc():
    """Table 4-1 over 3 pages, header repeated on each. On page 3 Docling joined two columns ("Hole From"), so it has 2."""
    p1 = [HDR] + [[f"A{i}", "<b>1</b>", "2"] for i in range(1, 12)]
    p2 = [HDR] + [[f"B{i}", "1", "2"] for i in range(1, 4)]
    p3 = [["Hole From", "To"]] + [[f"C{i}", "1"] for i in range(1, 3)]
    texts = [text(0, 1, 'Table 4-1: "Holes" & more', "caption", parent="#/tables/0")]
    tables = [table(0, prov(1, 100, 720), p1, captions=["#/texts/0"], children=["#/texts/0"]),
              table(1, prov(2, 60, 400), p2), table(2, prov(3, 60, 400), p3),
              table(3, prov(4, 60, 400), [["x"], ["y"]])]
    return document(tables, texts, [f"#/tables/{i}" for i in range(4)])


@pytest.fixture
def data(tmp_path):
    doc = long_doc()
    for stage, d in (("02_post_processed", doc), ("06_merge_v1", merge_chains(doc, [[f"#/tables/{i}" for i in range(3)]]))):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / f"{DOC}.json").write_text(json.dumps(d))
    return tmp_path


def view(data, **options):
    out = data / "view.html"
    n = build(data, "06_merge_v1", [DOC], out, **options)
    html = out.read_text()
    body = html[html.index("<section>"):]
    before, after = body.split("<h3>After: ")
    return n, html, before, after


def test_both_sides(data):
    n, html, before, after = view(data)
    assert n == 1 and "Test Corp. 01012025, pages 1–3" in html
    assert "Before: 3 separate tables" in before and "1 table, 17 rows × 3 columns" in after
    for page, size in ((1, "12 rows × 3 columns"), (2, "4 rows × 3 columns"), (3, "3 rows × 2 columns")):
        assert f"<b>Page {page}</b><span>{size}" in before
    assert "Columns differ: 2 to 3" in before
    assert after.count("joined here") == 2 and before.count("page break") == 2


def test_join_is_visible_in_long_tables(data):
    _, _, before, after = view(data)
    for side in (before, after):
        assert "⋯ 8 rows ⋯" in side  # page 1 has 12 rows: the first 2 and the last 2 are shown
        assert ">A11<" in side and ">B1<" in side and ">A5<" not in side
    assert after.index(">A11<") < after.index("joined here: page 2") < after.index(">B1<")


def test_repeated_header_is_crossed_out_and_filled_cells_are_hatched(data):
    _, _, before, after = view(data)
    assert before.count("<tr class=dropped>") == 2 and "dropped" not in after  # pages 2 and 3
    assert "filled" not in before and after.count('class="filled"') == 2  # page 3: 2 rows, 1 column short


def test_text_is_escaped(data):
    _, html, _, _ = view(data)
    assert "<b>1</b>" not in html and "&lt;b&gt;1&lt;/b&gt;" in html
    assert "Table 4-1: &quot;Holes&quot; &amp; more" in html


def test_pages_folds_the_other_pieces(data):
    _, _, before, after = view(data, pages=range(2, 4))
    assert "1 more table on page 1" in before and "<b>Page 1</b>" not in before and "<b>Page 2</b>" in before
    assert ">Hole<" in after and ">A1<" not in after  # the header stays, page 1's rows don't
    assert "⋯ 11 rows from page 1 ⋯" in after


def test_piece_without_rows(data):
    doc = long_doc()
    doc["tables"][1] = table(1, prov(2, 60, 400), [])  # a scanned page: Docling finds the table but no rows
    for stage, d in (("02_post_processed", doc), ("06_merge_v1", merge_chains(doc, [["#/tables/0", "#/tables/1"]]))):
        (data / stage / f"{DOC}.json").write_text(json.dumps(d))
    _, _, before, after = view(data)
    assert "0 rows × 0 columns" in before and "no rows found on page 2" in after


def test_filters(data):
    assert view(data, doc_text="test_corp", only_different=True, limit=5)[0] == 1
    for options in ({"doc_text": "other"}, {"pages": range(4, 5)}, {"limit": 0}):
        with pytest.raises(SystemExit, match="no merged table"):
            view(data, **options)


def test_stage_made_from_another_input_is_refused(data):
    f = data / "02_post_processed" / f"{DOC}.json"
    d = json.loads(f.read_text())
    d["tables"][1]["data"]["num_rows"] = 2
    f.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="don't match"):
        view(data)


def test_wide_table_leaves_out_the_middle_columns():
    assert shown_cols(8) == list(range(8)) and shown_cols(20) == [0, 1, 2, None, 17, 18, 19]
    row = [cell(0, j, f"c{j}") for j in range(20)]
    html = row_cells(row, own_cols=18)
    assert ">c2<" in html and ">c3<" not in html and ">c17<" in html and html.count("filled") == 2
    title = {**cell(0, 0, "Assays"), "end_col_offset_idx": 20}
    assert row_cells([title] * 20, own_cols=20).count("<td") == 1  # one cell across the whole table, also over the gap


def test_names_and_page_ranges():
    assert short_name(DOC) == "Test Corp. 01012025" and short_name("report") == "report"
    assert page_range("131-132") == range(131, 133) and page_range("7") == range(7, 8)


def test_command_line(data, monkeypatch, capsys):
    splits = data / "splits.json"
    splits.write_text(json.dumps({"dev": [DOC], "test": []}))
    out = data / "sub" / "page.html"
    monkeypatch.setattr(sys, "argv", ["merging", "--data", str(data), "--splits", str(splits), "view", "--split", "dev",
                                      "--stage", "06_merge_v1", "--doc", "Test", "--only-different-columns", "--out", str(out)])
    main()
    assert out.is_file() and "1 merged tables" in capsys.readouterr().out
