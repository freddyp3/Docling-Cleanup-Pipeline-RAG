import pandas as pd
import pytest

from src.filtering.analysis import analyze, best_cut, category_columns, run


def frame() -> pd.DataFrame:
    """6 logos on page 1 with few colours; 10 others spread out. on_page1 separates perfectly."""
    rows = []
    for i in range(6):
        rows.append({"doc": "d", "page": 1, "ref": f"#/pictures/{i}", "label": "logo", "on_page1": 1, "n_colours": 3 + i, "kw_report": 1})
    for i in range(10):
        label = ["none", "header_footer"][i % 2]
        rows.append({"doc": "d", "page": 2 + i, "ref": f"#/pictures/{6 + i}", "label": label, "on_page1": 0, "n_colours": 5 + 3 * i, "kw_report": i % 2})
    rows.append({"doc": "d", "page": 1, "ref": "#/pictures/99", "label": "", "on_page1": 1, "n_colours": 1, "kw_report": 1})
    return pd.DataFrame(rows)


def test_best_cut_finds_the_separating_threshold():
    import numpy as np

    pos = np.array([True, True, False, False, False])
    cut = best_cut("x", np.array([1.0, 2.0, 5.0, 6.0, 7.0]), pos)
    assert (cut.side, cut.value, cut.balanced_acc, cut.caught, cut.others_caught) == ("<=", 2.0, 1.0, 2, 0)
    flipped = best_cut("x", -np.array([1.0, 2.0, 5.0, 6.0, 7.0]), pos)
    assert (flipped.side, flipped.balanced_acc) == (">=", 1.0)


def test_category_columns_expand_the_keywords():
    cols = category_columns("logo", ["doc", "label", "on_page1", "kw_report", "kw_near_prepared_by", "n_colours"])
    assert cols == ["on_page1", "n_colours", "kw_report", "kw_near_prepared_by"]


def test_analyze_ranks_features_and_skips_undecided():
    res = analyze(frame(), "logo")
    assert res["counts"]["logo"] == 6 and sum(res["counts"].values()) == 16  # the undecided row is left out
    top = res["cuts"][0]
    assert (top.feature, top.balanced_acc, top.caught, top.others_caught) == ("on_page1", 1.0, 6, 0)
    assert res["missed"].empty and res["false_caught"].empty
    kw = next(c for c in res["cuts"] if c.feature == "kw_report")
    assert kw.balanced_acc == pytest.approx(0.75)  # catches all logos, but also 5 of the 10 others


def test_run_writes_the_report(tmp_path):
    src = tmp_path / "dev_features.csv"
    frame().to_csv(src, index=False)
    md, cuts = run(src, "logo", tmp_path / "analysis", log=lambda *_: None)
    text = md.read_text()
    assert text.startswith("# T1.2 feature analysis: logo") and "`on_page1` | >= 1 | 100.0%" in text
    assert cuts.read_text().splitlines()[0].startswith("feature,side,cutoff,balanced_acc")
