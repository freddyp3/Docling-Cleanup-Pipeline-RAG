import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

from src.benchmark import captions, combined, figures, tables
from src.benchmark.combined import STAGES, run

# ---------- one small document that all three benchmarks can score ----------
# Pictures: 0 and 2 are real figures, 1 is a logo. Figure 2's caption (text 1) is not linked in 02.
# Tables: one per page, t0 on page 1 ... t5 on page 6.

TEXTS = [{"self_ref": f"#/texts/{i}", "label": "caption", "text": f"Figure {i + 1}"} for i in range(2)]
BOX = {"l": 50, "t": 700, "r": 550, "b": 100, "coord_origin": "BOTTOMLEFT"}
PICTURE_LABELS = {
    "#/pictures/0": {"furniture": "none", "caption_verdict": "correct"},
    "#/pictures/1": {"furniture": "logo", "caption_verdict": "intended"},
    "#/pictures/2": {"furniture": "none", "caption_verdict": "missing", "captions": ["#/texts/1"], "fixed": True},
}
PAIR_LABELS = [(0, 1, True), (1, 2, False), (2, 3, False), (3, 4, True), (4, 5, None)]  # 4-5 is undecided


def document(removed=(1,), caption_of=None, table_pages=((1,), (2,), (3,), (4,), (5,), (6,))) -> dict:
    """removed: pictures marked as furniture; caption_of: {picture: text}; table_pages: the pages of each table."""
    caption_of = caption_of or {0: 0}
    pictures = [
        {
            "self_ref": f"#/pictures/{i}",
            "content_layer": "furniture" if i in removed else "body",
            "captions": [{"$ref": f"#/texts/{caption_of[i]}"}] if i in caption_of else [],
            "prov": [{"page_no": 1}],
        }
        for i in range(3)
    ]
    tabs = [
        {"self_ref": f"#/tables/{i}", "label": "table", "prov": [{"page_no": p, "bbox": BOX} for p in pages]}
        for i, pages in enumerate(table_pages)
    ]
    return {
        "body": {"children": [{"$ref": t["self_ref"]} for t in tabs]},
        "texts": TEXTS,
        "pictures": pictures,
        "tables": tabs,
        "pages": {str(p): {"size": {"width": 600, "height": 800}} for p in range(1, 7)},
    }


def write(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    gt = tmp_path / "03_manual_refined"
    write(gt / "annotations" / "d1.json", {"doc": "d1", "base": "02_post_processed", "pictures": PICTURE_LABELS})
    pairs = [{"a": f"#/tables/{a}", "b": f"#/tables/{b}", "merge": m} for a, b, m in PAIR_LABELS]
    write(gt / "tables" / "d1.json", {"doc": "d1", "base": "02_post_processed", "pairs": pairs})
    write(tmp_path / "splits.json", {"dev": ["d1"], "test": []})

    for stage in {s for stages in STAGES["dev"].values() for s in stages}:
        write(tmp_path / stage / "d1.json", document())
    write(tmp_path / "01_raw_docling" / "d1.json", document(removed=()))
    write(tmp_path / "04_filter_v1" / "d1.json", document(removed=(1, 2)))  # the logo, and a real figure by mistake
    write(tmp_path / "05_caption_v2" / "d1.json", document(caption_of={0: 0, 2: 1}))  # finds figure 2's caption
    # joins 0-1 (right), 2-3 (wrong) and 4-5 (undecided, so ignored); misses 3-4
    write(tmp_path / "06_merge_v1" / "d1.json", document(table_pages=((1, 2), (3, 4), (5, 6))))
    return tmp_path


def go(data: Path, log=lambda *_: None, **kw) -> list[dict]:
    return run(data, data / "splits.json", "dev", data / "out", log=log, **kw)


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


# ---------- numbers ----------


def test_one_row_per_method_and_stage(data):
    expected = [(method, stage) for method in ("figures", "captions", "tables") for stage in STAGES["dev"][method]]
    assert [(r["benchmark"], r["stage"]) for r in go(data)] == expected
    rows = read_csv(data / "out" / "combined_dev_summary.csv")
    assert [(r["benchmark"], r["stage"]) for r in rows] == expected
    assert {r["split"] for r in rows} == {"dev"}


def test_hand_computed_values(data):
    by = {(r["benchmark"], r["stage"]): r for r in go(data)}

    def values(method, stage, *cols):
        return tuple(by[(method, stage)][c] for c in cols)

    # 3 pictures: the logo and 1 of the 2 real figures removed
    assert values("figures", "04_filter_v1", "n", "precision", "recall", "fpr") == (3, 0.5, 1.0, 0.5)
    assert values("figures", "02_post_processed", "precision", "recall", "fpr", "accuracy") == (1.0, 1.0, 0.0, 1.0)
    assert values("figures", "01_raw_docling", "precision", "recall", "fpr") == (None, 0.0, 0.0)
    # 2 real figures
    assert values("captions", "05_caption_v1", "n", "correct", "missing", "accuracy") == (2, 1, 1, 0.5)
    assert values("captions", "05_caption_v2", "n", "correct", "missing", "accuracy") == (2, 2, 0, 1.0)
    # 4 decided pairs: 2 merges (1 found), 2 separate (1 merged by mistake); the only fully decided chain is 0-1
    assert values("tables", "06_merge_v1", "n", "precision", "recall", "fpr", "chain_accuracy") == (4, 0.5, 0.5, 0.5, 1.0)
    assert values("tables", "02_post_processed", "n", "precision", "recall", "fpr", "chain_accuracy") == (4, None, 0.0, 0.0, 0.0)


def test_numbers_equal_the_three_separate_runs(data):
    go(data)
    args = dict(data_dir=data, splits_path=data / "splits.json", split="dev", out_dir=data / "separate", log=lambda *_: None)
    figures.run(stages=STAGES["dev"]["figures"], **args)
    captions.run(stages=STAGES["dev"]["captions"], **args)
    tables.run(stages=STAGES["dev"]["tables"], decided_only=True, **args)

    # the three benchmarks' own CSVs are the same files
    separate = {p.name: p.read_bytes() for p in (data / "separate").glob("*.csv")}
    assert len(separate) == 9
    assert {name: (data / "out" / name).read_bytes() for name in separate} == separate

    # and every rate, outcome count and n in the combined summary is the separate run's number
    rows = {(r["benchmark"], r["stage"]): r for r in read_csv(data / "out" / "combined_dev_summary.csv")}
    for method in ("figures", "captions", "tables"):
        for r in read_csv(data / "separate" / f"{method}_dev_summary.csv"):
            n = r.pop("n", None) or str(sum(int(r[k]) for k in ("tp", "fp", "fn", "tn")))
            numbers = {k: v for k, v in r.items() if k not in ("tp", "fp", "fn", "tn", "chains", "chains_exact")}
            row = rows[(method, r["stage"])]
            assert {k: row[k] for k in numbers} == numbers and row["n"] == n
            assert all(v == "" for k, v in row.items() if k not in (*numbers, "n", "benchmark", "split"))


# ---------- printed report ----------

HEADINGS = ("Figure filtering", "Caption correction", "Table merging")


def printed_tables(text: str) -> list[list[dict[str, str]]]:
    """Per heading: the rows of the table below it, as {column: value}."""
    starts = [text.index(h) for h in HEADINGS]
    assert starts == sorted(starts)
    out = []
    for start, end in zip(starts, [*starts[1:], len(text)]):
        lines = text[start:end].splitlines()
        top = next(i for i, line in enumerate(lines) if line.startswith("stage"))
        rows = []
        for line in lines[top + 2:]:  # skip the header and the rule under it
            if not line.strip():
                break
            rows.append(dict(zip(lines[top].split(), line.split(), strict=True)))
        out.append(rows)
    return out


def test_prints_one_table_per_method_with_its_own_columns(data):
    lines: list[str] = []
    go(data, log=lines.append)
    fig, cap, tab = printed_tables("\n".join(lines))
    assert [list(t[0]) for t in (fig, cap, tab)] == [
        ["stage", "n", "precision", "recall", "f1", "fpr", "accuracy"],
        ["stage", "n", *captions.OUTCOMES, "accuracy"],
        ["stage", "n", "precision", "recall", "f1", "fpr", "chain_accuracy"],
    ]
    for method, table in (("figures", fig), ("captions", cap), ("tables", tab)):
        assert [r["stage"] for r in table] == STAGES["dev"][method]
    assert {"stage": "04_filter_v1", "n": "3", "precision": "0.500", "recall": "1.000", "f1": "0.667", "fpr": "0.500",
            "accuracy": "0.667"} in fig
    assert tab[0]["precision"] == "—"  # 02 merges nothing: undefined


def test_csv_paths_come_last_and_exist(data):
    lines: list[str] = []
    go(data, log=lines.append)
    printed = "\n".join(lines).splitlines()
    first = next(i for i, line in enumerate(printed) if line.startswith("[csv] "))
    paths = [Path(line.removeprefix("[csv] ")) for line in printed[first:]]
    assert set(paths) == set((data / "out").glob("*.csv")) and len(paths) == 10


# ---------- stages and errors ----------


def test_test_split_scores_the_test_output_of_the_figure_filter(data):
    (data / "04_filter_v1").rename(data / "04_filter_v1_test")  # filtering writes the two splits to different folders
    write(data / "splits.json", {"dev": [], "test": ["d1"]})
    rows = run(data, data / "splits.json", "test", data / "out", log=lambda *_: None)
    assert [(r["benchmark"], r["stage"]) for r in rows] == [(m, s) for m, stages in STAGES["test"].items() for s in stages]
    assert "04_filter_v1_test" in [r["stage"] for r in rows]
    assert (data / "out" / "combined_test_summary.csv").exists()


def test_other_stages_can_be_passed(data):
    stages = {"figures": ["04_filter_v1"], "captions": ["05_caption_v1"], "tables": ["06_merge_v1"]}
    assert [(r["benchmark"], r["stage"]) for r in go(data, stages=stages)] == [(m, s[0]) for m, s in stages.items()]


def test_missing_stage_folders_are_all_named_before_anything_is_scored(data):
    shutil.rmtree(data / "05_caption_v2")
    shutil.rmtree(data / "06_merge_v1")
    with pytest.raises(SystemExit, match="stage folder not found") as e:
        go(data)
    missing = [line.split() for line in str(e.value).splitlines()[1:]]
    assert missing == [["captions:", str(data / "05_caption_v2")], ["tables:", str(data / "06_merge_v1")]]
    assert not (data / "out").exists()


def test_all_split_is_refused(data):
    with pytest.raises(SystemExit, match="dev or --split test"):
        run(data, data / "splits.json", "all", data / "out", log=lambda *_: None)


def test_command_line(data, monkeypatch, capsys):
    argv = ["combined", "--split", "dev", "--data", str(data), "--splits", str(data / "splits.json"), "--out", str(data / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    combined.main()
    printed = capsys.readouterr().out
    assert all(h in printed for h in HEADINGS)
    assert (data / "out" / "combined_dev_summary.csv").exists()
