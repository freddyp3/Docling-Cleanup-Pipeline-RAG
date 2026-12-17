import csv
import json
from pathlib import Path

import pytest

from src.benchmark.figures import Counts, run

# ---------- helpers ----------


def pic(i: int, layer: str, category: str | None = None) -> dict:
    anns = []
    if category:
        anns.append({"kind": "classification", "predicted_classes": [{"class_name": category, "confidence": 1.0}]})
    return {"self_ref": f"#/pictures/{i}", "content_layer": layer, "label": "picture", "annotations": anns}


def write_stage(data: Path, stage: str, doc: str, pictures: list[dict]) -> None:
    (data / stage).mkdir(parents=True, exist_ok=True)
    (data / stage / f"{doc}.json").write_text(json.dumps({"pictures": pictures}))


def write_gt(data: Path, doc: str, decisions: dict[int, str]) -> None:
    d = data / "03_manual_refined" / "annotations"
    d.mkdir(parents=True, exist_ok=True)
    pics = {f"#/pictures/{i}": {"furniture": v} for i, v in decisions.items()}
    pics["#/pictures/99"] = {"note": "touched but no furniture decision"}
    (d / f"{doc}.json").write_text(json.dumps({"doc": doc, "pictures": pics}))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """d1 (dev): 4 reviewed pictures + 1 unreviewed. d2 (test): 1 reviewed picture."""
    write_gt(tmp_path, "d1", {0: "logo", 1: "header_footer", 2: "none", 3: "decorative"})
    write_gt(tmp_path, "d2", {0: "logo"})

    # keep-everything baseline
    write_stage(tmp_path, "base", "d1", [pic(i, "body") for i in range(5)] + [pic(99, "body")])
    write_stage(tmp_path, "base", "d2", [pic(0, "body")])

    # a method with categories: removes 0 (logo, right), 2 (logo, wrong: not furniture), 3 (decorative, right),
    # 4 (unreviewed, must be ignored); misses 1
    write_stage(
        tmp_path,
        "method",
        "d1",
        [pic(0, "furniture", "logo"), pic(1, "body"), pic(2, "furniture", "logo"), pic(3, "furniture", "decorative"),
         pic(4, "furniture", "logo"), pic(99, "furniture", "logo")],
    )
    write_stage(tmp_path, "method", "d2", [pic(0, "furniture", "logo")])

    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["d1"], "test": ["d2"]}))
    return tmp_path


def go(data: Path, split="dev", stages=("base", "method")):
    return run(data, data / "splits.json", split, list(stages), data / "out", log=lambda *_: None)


# ---------- tests ----------


def test_counts_metrics_and_undefined_precision():
    c = Counts(tp=0, fp=0, fn=3, tn=1)
    m = c.metrics()
    assert m["precision"] is None
    assert m["recall"] == 0
    assert m["f1"] == 0
    assert m["accuracy"] == 0.25


def test_overall_scores_only_reviewed_pictures_in_split(data):
    base, method = go(data)
    assert (base.overall.tp, base.overall.fp, base.overall.fn, base.overall.tn) == (0, 0, 3, 1)
    assert (method.overall.tp, method.overall.fp, method.overall.fn, method.overall.tn) == (2, 1, 1, 0)
    m = method.overall.metrics()
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(0.5)


def test_by_category(data):
    base, method = go(data)
    assert not base.has_categories
    assert method.has_categories
    cat = {k: v.metrics() for k, v in method.by_category.items()}
    assert cat["logo"] == {"recall": 1.0, "precision": 0.5, "f1": pytest.approx(2 / 3)}  # 2 labelled logo, 1 of them is, 1 logo in all
    assert cat["header_footer"] == {"recall": 0.0, "precision": None, "f1": 0.0}
    assert cat["decorative"] == {"recall": 1.0, "precision": 1.0, "f1": 1.0}
    assert cat["other"] == {"recall": None, "precision": None, "f1": None}


def test_split_selects_docs(data):
    (method,) = go(data, split="test", stages=["method"])
    assert set(method.by_doc) == {"d2"}
    (method,) = go(data, split="all", stages=["method"])
    assert set(method.by_doc) == {"d1", "d2"}
    assert method.overall.tp == 3


def test_csv_output(data):
    go(data)
    rows = list(csv.DictReader((data / "out" / "figures_dev_summary.csv").open()))
    assert [r["stage"] for r in rows] == ["base", "method"]
    assert rows[1]["tp"] == "2"
    assert (data / "out" / "figures_dev_by_category.csv").exists()
    assert (data / "out" / "figures_dev_by_doc.csv").exists()


def test_missing_picture_in_prediction_errors(data):
    write_stage(data, "broken", "d1", [pic(0, "body")])
    with pytest.raises(SystemExit, match="not in prediction"):
        go(data, stages=["broken"])


def test_no_ground_truth_errors(data):
    (data / "splits.json").write_text(json.dumps({"dev": ["nope"], "test": []}))
    with pytest.raises(SystemExit, match="no reviewed pictures"):
        go(data)


# ---------- false positive rate ----------


def printed_row(lines: list[str], stage: str) -> dict[str, str]:
    """The stage's row of the printed overall table, as {column: value}."""
    header = next(line for line in lines if line.startswith("stage"))
    row = next(line for line in lines if line.startswith(stage + " "))
    return dict(zip(header.split(), row.split()))


def test_false_positive_rate_hand_computed():
    # 4 real figures (fp + tn), 1 of them removed; the furniture (tp, fn) plays no part
    assert Counts(tp=6, fp=1, fn=2, tn=3).metrics()["fpr"] == 0.25
    assert Counts(tp=6, fp=0, fn=2, tn=4).metrics()["fpr"] == 0.0
    assert Counts(tp=6, fp=0, fn=2, tn=0).metrics()["fpr"] is None  # no real figures: undefined


def test_false_positive_rate_in_printed_table_and_csvs(data):
    # d1: 4 real figures (1 removed) and a logo (removed). d3: only a logo, so that doc has no rate.
    write_gt(data, "d1", {0: "none", 1: "none", 2: "none", 3: "none", 4: "logo"})
    write_gt(data, "d3", {0: "logo"})
    write_stage(data, "m", "d1", [pic(0, "furniture"), pic(1, "body"), pic(2, "body"), pic(3, "body"), pic(4, "furniture")])
    write_stage(data, "m", "d3", [pic(0, "furniture")])
    (data / "splits.json").write_text(json.dumps({"dev": ["d1", "d3"], "test": []}))
    lines: list[str] = []
    run(data, data / "splits.json", "dev", ["m"], data / "out", log=lines.append)

    assert printed_row(lines, "m") == {"stage": "m", "TP": "2", "FP": "1", "FN": "0", "TN": "3",
                                       "P": "0.667", "R": "1.000", "F1": "0.800", "FPR": "0.250", "Acc": "0.833"}
    (summary,) = csv.DictReader((data / "out" / "figures_dev_summary.csv").open())
    assert summary["fpr"] == "0.25"
    by_doc = {r["doc"]: r["fpr"] for r in csv.DictReader((data / "out" / "figures_dev_by_doc.csv").open())}
    assert by_doc == {"d1": "0.25", "d3": ""}
