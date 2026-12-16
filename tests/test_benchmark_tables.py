import csv
import json
from pathlib import Path

import pytest

from src.benchmark.tables import candidate_pairs, chains, iou, run

H = 800.0


def prov(page: int, top: float, bottom: float, left: float = 50, right: float = 550) -> dict:
    # BOTTOMLEFT origin, as Docling writes table provs
    return {"page_no": page, "bbox": {"l": left, "t": H - top, "r": right, "b": H - bottom, "coord_origin": "BOTTOMLEFT"}}


def table(i: int, *provs: dict, layer: str = "body") -> dict:
    return {"self_ref": f"#/tables/{i}", "label": "table", "content_layer": layer, "prov": list(provs), "children": []}


def text(i: int, page: int, layer: str = "body") -> dict:
    return {"self_ref": f"#/texts/{i}", "label": "text", "content_layer": layer, "prov": [prov(page, 10, 20)],
            "children": [], "text": "x"}


def document(tables: list[dict], texts: list[dict] = (), order: list[str] | None = None, pages: int = 6) -> dict:
    items = [*tables, *texts]
    order = order or [it["self_ref"] for it in items]
    return {
        "body": {"children": [{"$ref": r} for r in order]},
        "texts": list(texts),
        "tables": tables,
        "pictures": [],
        "groups": [],
        "pages": {str(p): {"size": {"width": 600.0, "height": H}, "page_no": p} for p in range(1, pages + 1)},
    }


# 02: t0 p1 | t1 p2, t2 p3 (a 3-page table) | t3 p4 alone | t4 p5 + t5 p6 (a 2-page table)
BASE_TABLES = [
    table(0, prov(1, 500, 780)),
    table(1, prov(2, 40, 780)),
    table(2, prov(3, 40, 300)),
    table(3, prov(4, 100, 200)),
    table(4, prov(5, 600, 780)),
    table(5, prov(6, 40, 200)),
]
GT_PAIRS = [  # every candidate pair of the base doc, labelled
    ("#/tables/0", "#/tables/1", True),
    ("#/tables/1", "#/tables/2", True),
    ("#/tables/2", "#/tables/3", False),
    ("#/tables/3", "#/tables/4", False),
    ("#/tables/4", "#/tables/5", True),
]


def write(data: Path, stage: str, doc: str, d: dict) -> None:
    (data / stage).mkdir(parents=True, exist_ok=True)
    (data / stage / f"{doc}.json").write_text(json.dumps(d))


def write_gt(data: Path, doc: str, pairs) -> None:
    d = data / "03_manual_refined" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"a": a, "b": b, "merge": m} for a, b, m in pairs]
    (d / f"{doc}.json").write_text(json.dumps({"doc": doc, "base": "02_post_processed", "pairs": rows}))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    base = document(BASE_TABLES)
    for stage in ("01_raw_docling", "02_post_processed"):
        write(tmp_path, stage, "d1", base)
    write_gt(tmp_path, "d1", GT_PAIRS)

    # method: merges t0+t1 (right) but not t2 (chain 0-1-2 not exact), merges t3+t4 (wrong),
    # leaves t5 alone (misses 4-5). Provs are slightly shifted to test IoU matching.
    merged = [
        table(0, prov(1, 502, 778), prov(2, 42, 778)),
        table(1, prov(3, 40, 300)),
        table(2, prov(4, 100, 200), prov(5, 600, 780)),
        table(3, prov(6, 40, 200)),
    ]
    write(tmp_path, "method", "d1", document(merged))
    # perfect method
    perfect = [
        table(0, prov(1, 500, 780), prov(2, 40, 780), prov(3, 40, 300)),
        table(1, prov(4, 100, 200)),
        table(2, prov(5, 600, 780), prov(6, 40, 200)),
    ]
    write(tmp_path, "perfect", "d1", document(perfect))
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["d1"], "test": []}))
    return tmp_path


def go(data: Path, stages):
    return run(data, data / "splits.json", "dev", list(stages), data / "out", log=lambda *_: None)


def test_candidate_pairs_follow_reading_order_and_adjacent_pages():
    t = [table(0, prov(1, 500, 780)), table(1, prov(2, 40, 300)), table(2, prov(4, 40, 300)),
         table(3, prov(5, 40, 300), layer="furniture"), table(4, prov(5, 400, 500))]
    d = document(t, [text(0, 2)], order=["#/tables/0", "#/texts/0", "#/tables/1", "#/tables/2", "#/tables/3", "#/tables/4"])
    pairs = [(p["a"], p["b"]) for p in candidate_pairs(d)]
    # 0->1 adjacent pages (text in between is still a candidate); 1->2 skips page 3; 2->4 skips furniture t3
    assert pairs == [("#/tables/0", "#/tables/1"), ("#/tables/2", "#/tables/4")]


def test_candidate_pairs_walk_into_groups():
    t = [table(0, prov(1, 500, 780)), table(1, prov(2, 40, 300))]
    d = document(t, order=["#/groups/0"])
    d["groups"] = [{"self_ref": "#/groups/0", "children": [{"$ref": "#/tables/0"}, {"$ref": "#/tables/1"}],
                    "content_layer": "body"}]
    assert [(p["a"], p["b"]) for p in candidate_pairs(d)] == [("#/tables/0", "#/tables/1")]


def test_chains():
    got = chains({("a", "b"), ("b", "c"), ("x", "y")})
    assert sorted(map(sorted, got)) == [["a", "b", "c"], ["x", "y"]]


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_baselines_predict_nothing(data):
    raw, post = go(data, ["01_raw_docling", "02_post_processed"])
    for r in (raw, post):
        c, m = r.overall, r.overall.metrics()
        assert (c.tp, c.fp, c.fn) == (0, 0, 3)
        assert m["precision"] is None and m["recall"] == 0 and m["f1"] == 0
        assert (c.chains, c.chains_exact) == (2, 0)


def test_method_pairs_and_chains(data):
    (r,) = go(data, ["method"])
    c, m = r.overall, r.overall.metrics()
    assert (c.tp, c.fp, c.fn) == (1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == pytest.approx(1 / 3)
    assert (c.chains, c.chains_exact) == (2, 0)
    outcomes = {(a, b): o for _, a, b, o in r.pairs}
    assert outcomes[("#/tables/0", "#/tables/1")] == "tp"
    assert outcomes[("#/tables/3", "#/tables/4")] == "fp"
    assert outcomes[("#/tables/4", "#/tables/5")] == "fn"


def test_perfect_method(data):
    (r,) = go(data, ["perfect"])
    m = r.overall.metrics()
    assert m["precision"] == m["recall"] == m["f1"] == m["chain_accuracy"] == 1


def test_csvs(data):
    go(data, ["02_post_processed", "method"])
    rows = list(csv.DictReader((data / "out" / "tables_dev_summary.csv").open()))
    assert [r["stage"] for r in rows] == ["02_post_processed", "method"]
    assert rows[1]["tp"] == "1" and rows[1]["chains"] == "2"
    by_pair = list(csv.DictReader((data / "out" / "tables_dev_by_pair.csv").open()))
    assert len([r for r in by_pair if r["stage"] == "method"]) == 4  # 3 gold pairs + 1 fp
    assert (data / "out" / "tables_dev_by_doc.csv").exists()


def test_unmatched_prov_stops(data):
    write(data, "bad", "d1", document([table(0, prov(1, 10, 20, 0, 5), prov(2, 40, 780))]))
    with pytest.raises(SystemExit, match="matches no"):
        go(data, ["bad"])


def test_undecided_pair_stops(data):
    write_gt(data, "d1", [("#/tables/0", "#/tables/1", None)])
    with pytest.raises(SystemExit, match="no merge decision"):
        go(data, ["02_post_processed"])


def test_unknown_table_stops(data):
    write_gt(data, "d1", [("#/tables/0", "#/tables/9", True)])
    with pytest.raises(SystemExit, match="not in 02_post_processed"):
        go(data, ["02_post_processed"])


def test_decided_only_skips_undecided_pairs(data):
    # 1->2 undecided: the 0-1-2 chain is not scored, nor are predictions on 1->2
    write_gt(data, "d1", [(a, b, None if (a, b) == ("#/tables/1", "#/tables/2") else m) for a, b, m in GT_PAIRS])
    with pytest.raises(SystemExit, match="decided-only"):
        go(data, ["02_post_processed"])
    post, perfect = run(data, data / "splits.json", "dev", ["02_post_processed", "perfect"], data / "out",
                        log=lambda *_: None, decided_only=True)
    assert (post.overall.tp, post.overall.fp, post.overall.fn) == (0, 0, 2)
    assert (perfect.overall.tp, perfect.overall.fp, perfect.overall.fn) == (2, 0, 0)
    assert (perfect.overall.chains, perfect.overall.chains_exact) == (1, 1)  # only 4-5


def test_candidate_pairs_skip_not_data_tables():
    # t1 is a page header detected as a table: t0 (p1) and t2 (p2) pair across it
    t = [table(0, prov(1, 500, 780)), table(1, prov(2, 10, 30)), table(2, prov(2, 40, 300))]
    d = document(t)
    assert [(p["a"], p["b"]) for p in candidate_pairs(d)] == [("#/tables/0", "#/tables/1")]
    assert [(p["a"], p["b"]) for p in candidate_pairs(d, {"#/tables/1"})] == [("#/tables/0", "#/tables/2")]


def test_pairs_touching_not_data_tables_are_not_scored(data):
    # t0 and t1 are a table of contents: pair 0-1 and 1-2 leave the ground truth, the 0-1-2 chain goes with them
    (data / "03_manual_refined" / "tables_not_data.json").write_text(json.dumps(
        {"about": "", "docs": {"d1": {"#/tables/0": {"kind": "toc", "page": 1}, "#/tables/1": {"kind": "toc", "page": 2}}}}))
    (perfect,) = go(data, ["perfect"])
    c = perfect.overall
    assert (c.tp, c.fp, c.fn, c.chains, c.chains_exact) == (1, 0, 0, 1, 1)


# ---------- false positive rate ----------
# GT_PAIRS has two separate pairs, 2-3 and 3-4; "method" merges 3-4.


def counts(result) -> tuple[int, int, int, int]:
    c = result.overall
    return c.tp, c.fp, c.fn, c.tn


def fpr(result) -> float | None:
    return result.overall.metrics()["fpr"]


def relabel(changes: dict[tuple[int, int], bool | None]) -> list[tuple]:
    """GT_PAIRS with other labels for some pairs, given by table numbers."""
    changes = {(f"#/tables/{a}", f"#/tables/{b}"): m for (a, b), m in changes.items()}
    return [(a, b, changes.get((a, b), m)) for a, b, m in GT_PAIRS]


def test_false_positive_rate_hand_computed(data):
    post, method, perfect = go(data, ["02_post_processed", "method", "perfect"])
    assert (counts(post), fpr(post)) == ((0, 0, 3, 2), 0.0)
    assert (counts(method), fpr(method)) == ((1, 1, 2, 1), 0.5)  # 1 of the 2 separate pairs merged
    assert (counts(perfect), fpr(perfect)) == ((3, 0, 0, 2), 0.0)


def test_false_positive_rate_is_undefined_without_separate_pairs(data):
    write_gt(data, "d1", [p for p in GT_PAIRS if p[2]])
    (perfect,) = go(data, ["perfect"])
    assert fpr(perfect) is None


def test_false_positive_rate_counts_decided_pairs_only(data):
    def score(changes):
        write_gt(data, "d1", relabel(changes))
        return run(data, data / "splits.json", "dev", ["method"], data / "out", log=lambda *_: None, decided_only=True)[0]

    assert fpr(score({(2, 3): None})) == 1.0  # 3-4 is the only separate pair left, and it was merged
    assert fpr(score({(3, 4): None})) == 0.0  # the wrong merge is on an undecided pair: ignored
    assert fpr(score({(2, 3): None, (3, 4): None})) is None


def test_false_positive_rate_leaves_out_tables_that_are_not_data_tables(data):
    # t2 is a table of contents: the separate pair 2-3 goes, 3-4 stays
    (data / "03_manual_refined" / "tables_not_data.json").write_text(json.dumps(
        {"about": "", "docs": {"d1": {"#/tables/2": {"kind": "toc", "page": 3}}}}))
    (method,) = go(data, ["method"])
    assert (method.overall.fp, method.overall.tn, fpr(method)) == (1, 0, 1.0)


def test_merge_of_tables_that_are_no_candidate_pair_is_a_false_positive(data):
    # t0 (p1) joined straight to t2 (p3): never a pair to decide, still a wrong merge, so the rate stays within 0-1
    write(data, "skips", "d1", document([table(0, prov(1, 500, 780), prov(3, 40, 300))]))
    (skips,) = go(data, ["skips"])
    assert (counts(skips), fpr(skips)) == ((0, 1, 3, 2), pytest.approx(1 / 3))


def test_false_positive_rate_in_printed_table_and_csvs(data):
    lines: list[str] = []
    run(data, data / "splits.json", "dev", ["method"], data / "out", log=lines.append)
    header = next(line for line in lines if line.startswith("stage"))
    row = next(line for line in lines if line.startswith("method "))
    assert dict(zip(header.split(), row.split())) == {
        "stage": "method", "TP": "1", "FP": "1", "FN": "2", "TN": "1", "P": "0.500", "R": "0.333", "F1": "0.400",
        "FPR": "0.500", "chains": "2", "exact": "0", "ChAcc": "0.000"}
    for name in ("tables_dev_summary", "tables_dev_by_doc"):
        (r,) = csv.DictReader((data / "out" / f"{name}.csv").open())
        assert (r["tn"], r["fpr"]) == ("1", "0.5"), name
