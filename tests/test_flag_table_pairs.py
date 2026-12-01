import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("flag", Path(__file__).resolve().parents[1] / "scripts" / "flag_table_pairs.py")
flag_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flag_mod)
rule, flag = flag_mod.rule, flag_mod.flag


def feats(**kw):
    f = dict(cols_a=3, cols_b=3, first_a=["hole", "from", "to"], first_b=["dh-1", "1", "2"], cap_a="", cap_b="",
             space_below=0.1, space_above=0.1, between=[])
    f.update(kw)
    return f


def test_continued_marker_merges():
    assert rule(feats(cap_b="Table 10-2 (cont'd)", cols_b=5))[0] == "merge"
    assert rule(feats(between=[("caption", "Table 7 continued")]))[0] == "merge"


def test_long_text_with_continued_is_not_a_marker():
    para = "Drilling continued in 2019 " + "x" * 200
    assert rule(feats(between=[("text", para)])) == ("separate", "paragraph between")


def test_titles():
    assert rule(feats(cap_a="Table 4: Samples", cap_b="Table 5: Results"))[0] == "separate"
    assert rule(feats(cap_a="Table 4: Samples", cap_b="Table 4: Samples"))[0] == "merge"


def test_heading_between_separates():
    assert rule(feats(between=[("section_header", "11.2 Assays")]))[0] == "separate"


def test_header_repeat_and_geometry():
    assert rule(feats(first_b=["hole", "from", "to"], space_below=0.6)) == ("merge", "header row repeats")
    assert rule(feats())[0] == "merge"
    ans, why = rule(feats(cols_b=4))
    assert ans == "unclear" and "columns 3 vs 4" in why


def test_flag():
    assert flag("merge", "x", {"merge": True, "sure": True}) is None
    assert "suggestion says separate" in flag("merge", "x", {"merge": False, "sure": True})
    assert "unsure" in flag("separate", "x", {"merge": False, "sure": False})
    assert flag("unclear", "x", {"merge": True, "sure": True}).startswith("rule unclear")


def grid_table(rows):
    return {"data": {"grid": [[{"text": c} for c in r] for r in rows]}}


def test_table_of_contents_detection():
    toc = grid_table([["1.0", "SUMMARY .............", "1"], ["7.2", "Geology ............", "45"],
                      ["Figure 4-1: Location map", "4-2"], ["Appendix A ..........", "xii"]])
    assert flag_mod.is_toc(toc)
    data = grid_table([["Hole", "From", "To", "Au"], ["DH-1", "12.0", "14.5", "3.2"], ["DH-2", "1.0", "2.0", "0.4"]])
    assert not flag_mod.is_toc(data)
    samples = grid_table([["S123 Prop 512345 5432100 17 2 3 45"], ["S124 Prop 512346 5432101 17 2 3 46"],
                          ["S125 Prop 512347 5432102 17 2 3 47"]])
    assert not flag_mod.is_toc(samples)
