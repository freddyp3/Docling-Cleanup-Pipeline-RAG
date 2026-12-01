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
