import csv
import json
from pathlib import Path

import pytest

from src.benchmark import captions, figures
from src.benchmark.combined import CAPTION_STAGES, FIGURE_STAGES, format_table, run

TEXTS = [{"self_ref": "#/texts/0", "label": "caption", "text": "Figure 1 A", "orig": "Figure 1 A"}]


def pic(i: int, layer: str, caps=(), page: int = 1) -> dict:
    return {
        "self_ref": f"#/pictures/{i}",
        "content_layer": layer,
        "label": "picture",
        "captions": [{"$ref": f"#/texts/{c}"} for c in caps],
        "prov": [{"page_no": page}],
        "annotations": [],
    }


def write_stage(data: Path, stage: str, doc: str, pictures: list[dict]) -> None:
    (data / stage).mkdir(parents=True, exist_ok=True)
    (data / stage / f"{doc}.json").write_text(json.dumps({"texts": TEXTS, "pictures": pictures}))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Dev doc d1: picture 0 is a captioned figure, picture 1 is furniture (a logo)."""
    ann = tmp_path / "03_manual_refined" / "annotations"
    ann.mkdir(parents=True)
    pics = {
        "#/pictures/0": {"furniture": "none", "caption_verdict": "correct"},
        "#/pictures/1": {"furniture": "logo", "caption_verdict": "intended"},
    }
    (ann / "d1.json").write_text(json.dumps({"doc": "d1", "base": "02_post_processed", "pictures": pics}))
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["d1"], "test": []}))

    keep_all = [pic(0, "body", [0]), pic(1, "body")]
    for stage in {*FIGURE_STAGES["dev"], *CAPTION_STAGES}:
        write_stage(tmp_path, stage, "d1", keep_all)
    # the v1 filter removes the logo
    write_stage(tmp_path, "04_filter_v1", "d1", [pic(0, "body", [0]), pic(1, "furniture")])
    return tmp_path


def go(data: Path, **kw):
    return run(data, data / "splits.json", "dev", data / "out", log=lambda *_: None, **kw)


def test_one_row_per_benchmark_and_stage(data):
    rows = go(data)
    assert [(r["benchmark"], r["stage"]) for r in rows] == [
        *(("figures", s) for s in FIGURE_STAGES["dev"]),
        *(("captions", s) for s in CAPTION_STAGES),
    ]


def test_numbers_match_the_individual_benchmarks(data):
    rows = go(data)
    fig = figures.run(data, data / "splits.json", "dev", FIGURE_STAGES["dev"], data / "o1", log=lambda *_: None)
    cap = captions.run(data, data / "splits.json", "dev", CAPTION_STAGES, data / "o2", log=lambda *_: None)
    by = {(r["benchmark"], r["stage"]): r for r in rows}
    for r in fig:
        row, m = by[("figures", r.stage)], r.overall.metrics()
        assert row["n"] == r.overall.n
        assert row["recall"] == m["recall"] and row["precision"] == m["precision"] and row["f1"] == m["f1"]
    for r in cap:
        row = by[("captions", r.stage)]
        assert row["n"] == r.overall.n and row["accuracy"] == r.overall.accuracy
        assert all(row[o] == r.overall.counts[o] for o in captions.OUTCOMES)


def test_hand_checked_values(data):
    by = {(r["benchmark"], r["stage"]): r for r in go(data)}
    assert by[("figures", "01_raw_docling")]["recall"] == 0.0
    v1 = by[("figures", "04_filter_v1")]
    assert (v1["precision"], v1["recall"], v1["f1"], v1["accuracy"]) == (1.0, 1.0, 1.0, 1.0)
    assert by[("captions", "05_caption_v1")]["correct"] == 1


def test_csv_files_written(data):
    go(data)
    out = data / "out"
    for name in ("figures_dev_summary", "figures_dev_by_doc", "figures_dev_by_category",
                 "captions_dev_summary", "captions_dev_by_doc", "captions_dev_by_picture", "combined_dev_summary"):
        assert (out / f"{name}.csv").exists(), name
    rows = list(csv.DictReader((out / "combined_dev_summary.csv").open()))
    assert len(rows) == 6 and rows[0]["benchmark"] == "figures"


def test_table_has_every_stage(data):
    table = format_table(go(data))
    for stage in {*FIGURE_STAGES["dev"], *CAPTION_STAGES}:
        assert stage in table
    assert table.count("\n") == 7  # header, rule, 6 rows


def test_test_split_uses_the_test_filter_folder():
    assert FIGURE_STAGES["test"][-1] == "04_filter_v1_test"


def test_all_split_is_refused(data):
    with pytest.raises(SystemExit, match="dev or --split test"):
        run(data, data / "splits.json", "all", data / "out", log=lambda *_: None)


def test_missing_stage_folder_errors(data):
    import shutil

    shutil.rmtree(data / "05_caption_v1")
    with pytest.raises(SystemExit, match="stage folder not found"):
        go(data)
