"""Cascade benchmark: the answer store, the scoring and the report, on hand-made pictures with numbers worked out by hand,
then whole runs on synthetic documents with fake tiers.

The worked example of docs/plan/03_benchmark.md: 13 reviewed pictures, tier vlm (min_conf 0.8) then frontier (min_conf 0.5).
"""

from __future__ import annotations

import csv
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.benchmark import __main__ as cli
from src.benchmark import cascade as bench
from src.benchmark.cascade import PICTURE_COLUMNS, JsonlAnswers, Picture, Row, Share, format_header, format_report, score, write_csvs
from src.cascade.cascade import Cascade, Memory
from src.cascade.types import Answer, TierError
from src.cascade.vlm import VlmTier
from src.config import Settings
from src.filtering.model import Model
from src.pipeline.steps import Models, clean
from tests.test_cascade import FakeTier, fake_server
from tests.test_pipeline import DOCS, report

REPO = Path(__file__).resolve().parents[1]
TIERS = ["vlm", "frontier"]


def vlm(label: str, confidence: float) -> Answer:
    return Answer(label, confidence, "vlm", "small")


def frontier(label: str, confidence: float) -> Answer:
    return Answer(label, confidence, "frontier", "big")


def picture(n: int, truth: str, lr_rule: str, rule: str, tier: str, vlm_answer=None, frontier_answer=None, has_image=True,
            doc: str = "doc_a") -> Picture:
    top = {"remove": "logo", "keep": "none"}.get(rule, "logo")
    if tier == "frontier" and frontier_answer is not None and rule == "remove":
        top = frontier_answer.label
    return Picture(doc, f"#/pictures/{n}", n, truth, has_image, lr_rule, "logo" if lr_rule != "keep" else "none", 0.5,
                   rule, top, tier, vlm_answer, frontier_answer)


def worked_example() -> list[Picture]:
    return [
        picture(1, "logo", "remove", "remove", "lr"),
        picture(2, "header_footer", "remove", "remove", "lr"),
        picture(3, "none", "remove", "remove", "lr"),
        picture(4, "none", "keep", "keep", "lr"),
        picture(5, "decorative", "keep", "keep", "lr"),
        picture(6, "logo", "pass_on", "remove", "vlm", vlm("logo", 0.9)),
        picture(7, "none", "pass_on", "keep", "vlm", vlm("none", 0.95)),
        picture(8, "none", "pass_on", "remove", "vlm", vlm("logo", 0.85)),
        picture(9, "other", "pass_on", "remove", "frontier", vlm("none", 0.5), frontier("other", 0.9)),
        picture(10, "none", "pass_on", "keep", "frontier", vlm("logo", 0.6), frontier("none", 0.7)),
        picture(11, "logo", "pass_on", "pass_on", "", vlm("logo", 0.7), frontier("logo", 0.4)),
        picture(12, "decorative", "pass_on", "pass_on", "", has_image=False),
        picture(13, "none", "pass_on", "keep", "frontier", None, frontier("none", 0.9)),
    ]


FIRST_RUN = {"asked_vlm": 7, "asked_frontier": 4, "solved_vlm": 3, "solved_frontier": 3, "failed_vlm": 1, "failed_frontier": 0,
             "remembered": 0}


# ---------- worked example ----------


def test_score_of_the_worked_example():
    assert score(worked_example(), TIERS) == [
        Row("reviewed pictures", 13, 13),
        Row("decided by logistic regression", 5, 5),
        Row("decided by vlm", None, 3),
        Row("decided by frontier", None, 3),
        Row("stayed unsure, kept", 8, 2),
        Row("of which without an image", 1, 1),
        Row("agreement with the reviewers, all", Share(7, 13), Share(8, 13)),
        Row("agreement, decided by logistic regression", Share(3, 5), Share(3, 5)),
        Row("agreement, decided by vlm", None, Share(2, 3)),
        Row("agreement, decided by frontier", None, Share(3, 3)),
        Row("agreement, stayed unsure", Share(4, 8), Share(0, 2)),
        Row("agreement, escalated pictures only", Share(4, 8), Share(5, 8)),
        Row("real figures removed (of the real figures)", Share(1, 6), Share(2, 6)),
        Row("furniture left in (of the furniture)", Share(5, 7), Share(3, 7)),
        Row("VLM and frontier give the same decision", None, Share(1, 3)),
    ]


def test_printed_report_of_the_worked_example():
    expected = """\
measure                                     logistic regression alone        cascade
------------------------------------------------------------------------------------
reviewed pictures                                                  13             13
decided by logistic regression                                      5              5
decided by vlm                                                                     3
decided by frontier                                                                3
stayed unsure, kept                                                 8              2
of which without an image                                           1              1
agreement with the reviewers, all                       7/13 (53.8 %)  8/13 (61.5 %)
agreement, decided by logistic regression                3/5 (60.0 %)   3/5 (60.0 %)
agreement, decided by vlm                                               2/3 (66.7 %)
agreement, decided by frontier                                         3/3 (100.0 %)
agreement, stayed unsure                                 4/8 (50.0 %)    0/2 (0.0 %)
agreement, escalated pictures only                       4/8 (50.0 %)   5/8 (62.5 %)
real figures removed (of the real figures)               1/6 (16.7 %)   2/6 (33.3 %)
furniture left in (of the furniture)                     5/7 (71.4 %)   3/7 (42.9 %)
VLM and frontier give the same decision                                 1/3 (33.3 %)

vlm: asked 7, solved 3, failed 1
frontier: asked 4, solved 3, failed 0
answers remembered from before: 0"""
    assert format_report(score(worked_example(), TIERS), TIERS, FIRST_RUN) == expected


def test_second_run_counters_are_printed():
    second = {**FIRST_RUN, "asked_vlm": 1, "asked_frontier": 0, "remembered": 10}
    text = format_report(score(worked_example(), TIERS), TIERS, second)
    assert text.splitlines()[-3:] == ["vlm: asked 1, solved 3, failed 1", "frontier: asked 0, solved 3, failed 0",
                                      "answers remembered from before: 10"]


def test_summary_csv_of_the_worked_example(tmp_path):
    pictures = worked_example()
    paths = write_csvs(tmp_path / "out", "dev", pictures, score(pictures, TIERS), FIRST_RUN)
    assert paths == [tmp_path / "out" / "cascade_dev_pictures.csv", tmp_path / "out" / "cascade_dev_summary.csv"]
    with paths[1].open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["split", "measure", "lr_count", "lr_total", "lr_share", "cascade_count", "cascade_total", "cascade_share"]
    body = [[r[1], *r[2:]] for r in rows[1:]]
    assert all(r[0] == "dev" for r in rows[1:])
    counts = {r[0]: (r[1], r[2], r[4], r[5]) for r in body}  # count and total per side
    assert counts == {
        "reviewed pictures": ("13", "", "13", ""),
        "decided by logistic regression": ("5", "", "5", ""),
        "decided by vlm": ("", "", "3", ""),
        "decided by frontier": ("", "", "3", ""),
        "stayed unsure, kept": ("8", "", "2", ""),
        "of which without an image": ("1", "", "1", ""),
        "agreement with the reviewers, all": ("7", "13", "8", "13"),
        "agreement, decided by logistic regression": ("3", "5", "3", "5"),
        "agreement, decided by vlm": ("", "", "2", "3"),
        "agreement, decided by frontier": ("", "", "3", "3"),
        "agreement, stayed unsure": ("4", "8", "0", "2"),
        "agreement, escalated pictures only": ("4", "8", "5", "8"),
        "real figures removed (of the real figures)": ("1", "6", "2", "6"),
        "furniture left in (of the furniture)": ("5", "7", "3", "7"),
        "VLM and frontier give the same decision": ("", "", "1", "3"),
        "asked_vlm": ("", "", "7", ""),
        "asked_frontier": ("", "", "4", ""),
        "solved_vlm": ("", "", "3", ""),
        "solved_frontier": ("", "", "3", ""),
        "failed_vlm": ("", "", "1", ""),
        "failed_frontier": ("", "", "0", ""),
        "remembered": ("", "", "0", ""),
    }
    assert [r[0] for r in body][:15] == [r.measure for r in score(pictures, TIERS)]  # the report's order
    shares = {r[0]: (r[3], r[6]) for r in body}
    assert float(shares["agreement with the reviewers, all"][0]) == 7 / 13
    assert float(shares["agreement with the reviewers, all"][1]) == 8 / 13
    assert float(shares["agreement, decided by frontier"][1]) == 1.0
    assert float(shares["agreement, stayed unsure"][1]) == 0.0
    assert float(shares["furniture left in (of the furniture)"][0]) == 5 / 7
    assert shares["reviewed pictures"] == ("", "")  # a count is never a share
    assert shares["decided by vlm"] == ("", "")


def test_picture_csv(tmp_path):
    pictures = worked_example()
    path = write_csvs(tmp_path, "test", pictures, score(pictures, TIERS), FIRST_RUN)[0]
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with path.open(newline="") as f:
        assert next(csv.reader(f)) == [
            "doc", "ref", "page", "truth", "should_remove", "has_image", "lr_rule", "lr_top", "lr_p_top", "lr_removes", "rule",
            "top", "tier", "removes", "lr_agrees", "cascade_agrees", "vlm_label", "vlm_confidence", "vlm_model",
            "frontier_label", "frontier_confidence", "frontier_model"]  # fmt: skip
    assert len(rows) == 13
    assert [r["ref"] for r in rows] == [f"#/pictures/{n}" for n in range(1, 14)]
    one, nine, twelve, thirteen = rows[0], rows[8], rows[11], rows[12]
    assert {k: one[k] for k in ("should_remove", "lr_removes", "removes", "lr_agrees", "cascade_agrees", "tier")} == {
        "should_remove": "1", "lr_removes": "1", "removes": "1", "lr_agrees": "1", "cascade_agrees": "1", "tier": "lr"}
    assert [one[k] for k in PICTURE_COLUMNS[16:]] == ["", "", "", "", "", ""]  # no answers
    assert [nine[k] for k in PICTURE_COLUMNS[16:]] == ["none", "0.5", "small", "other", "0.9", "big"]
    assert (nine["lr_rule"], nine["rule"], nine["top"], nine["tier"], nine["lr_agrees"], nine["cascade_agrees"]) == (
        "pass_on", "remove", "other", "frontier", "0", "1")
    assert (twelve["has_image"], twelve["rule"], twelve["tier"], twelve["vlm_label"], twelve["frontier_label"]) == (
        "0", "pass_on", "", "", "")
    assert [thirteen[k] for k in PICTURE_COLUMNS[16:]] == ["", "", "", "none", "0.9", "big"]  # the vlm failed


def test_header_names_tiers_without_url():
    tiers = [FakeTier(name="vlm", model="qwen2.5vl:3b", min_conf=0.8), FakeTier(name="frontier", model="claude", min_conf=0.5)]
    assert format_header("dev", 2, 13, tiers) == (
        "Cascade benchmark, split = dev: 2 documents, 13 reviewed pictures\n"
        "  tier vlm (qwen2.5vl:3b, min_conf 0.8)\n"
        "  tier frontier (claude, min_conf 0.5)")


# ---------- shares and edge cases ----------


@pytest.mark.parametrize(("k", "n", "text"), [
    (0, 0, "n/a"), (3, 3, "3/3 (100.0 %)"), (0, 2, "0/2 (0.0 %)"), (9999, 10000, "9999/10000 (>99.9 %)"),
    (1, 10000, "1/10000 (<0.1 %)"), (1, 3, "1/3 (33.3 %)"), (2, 3, "2/3 (66.7 %)"), (19999, 20000, "19999/20000 (>99.9 %)"),
])  # fmt: skip
def test_share_text(k, n, text):
    assert str(Share(k, n)) == text


def test_share_value():
    assert Share(0, 0).value is None
    assert Share(1, 3).value == 1 / 3
    assert Share(0, 2).value == 0.0


def test_empty_share_in_the_csv(tmp_path):
    pictures = [picture(1, "logo", "remove", "remove", "lr")]  # no real figure, nothing for the vlm
    rows = score(pictures, ["vlm"])
    path = write_csvs(tmp_path, "dev", pictures, rows, {})[1]
    with path.open(newline="") as f:
        by_measure = {r["measure"]: r for r in csv.DictReader(f)}
    real = by_measure["real figures removed (of the real figures)"]
    assert (real["lr_count"], real["lr_total"], real["lr_share"]) == ("0", "0", "")
    assert (real["cascade_count"], real["cascade_total"], real["cascade_share"]) == ("0", "0", "")
    assert by_measure["asked_vlm"]["cascade_count"] == "0"


def test_frontier_off():
    pictures = [
        picture(1, "logo", "remove", "remove", "lr"),
        picture(2, "logo", "pass_on", "remove", "vlm", vlm("logo", 0.9)),
        picture(3, "none", "pass_on", "pass_on", "", vlm("logo", 0.3)),
    ]
    rows = score(pictures, ["vlm"])
    measures = [r.measure for r in rows]
    assert "decided by vlm" in measures and "agreement, decided by vlm" in measures
    assert not [m for m in measures if "frontier" in m]
    assert len(rows) == 12  # 15 with both tiers, minus the two rows of the frontier and the VLM/frontier row
    text = format_report(rows, ["vlm"], {"asked_vlm": 2, "solved_vlm": 1})
    assert "frontier" not in text
    assert "vlm: asked 2, solved 1, failed 0" in text


def test_tier_that_decided_nothing_is_not_applicable():
    pictures = [
        picture(1, "none", "keep", "keep", "lr"),
        picture(2, "logo", "pass_on", "pass_on", "", vlm("logo", 0.3)),
        picture(3, "none", "pass_on", "pass_on", "", vlm("none", 0.2), frontier("none", 0.1)),
    ]
    rows = {r.measure: r for r in score(pictures, TIERS)}
    assert rows["decided by vlm"].cascade == 0
    assert rows["agreement, decided by vlm"].cascade == Share(0, 0)
    assert rows["agreement, decided by frontier"].cascade == Share(0, 0)
    assert rows["VLM and frontier give the same decision"].cascade == Share(1, 1)
    lines = format_report(list(rows.values()), TIERS, {}).splitlines()
    vlm_line = next(line for line in lines if line.startswith("agreement, decided by vlm"))
    assert vlm_line.split()[-1] == "n/a"
    assert "0.0 %" not in vlm_line and "100.0 %" not in vlm_line


def test_no_real_figure():
    pictures = [picture(1, "logo", "remove", "remove", "lr"), picture(2, "decorative", "keep", "keep", "lr")]
    rows = {r.measure: r for r in score(pictures, ["vlm"])}
    assert rows["real figures removed (of the real figures)"] == Row("real figures removed (of the real figures)", Share(0, 0),
                                                                     Share(0, 0))
    assert rows["furniture left in (of the furniture)"].lr == Share(1, 2)
    text = format_report(list(rows.values()), ["vlm"], {})
    line = next(x for x in text.splitlines() if x.startswith("real figures removed"))
    assert line.split()[-2:] == ["n/a", "n/a"]


def test_no_pictures():
    rows = score([], TIERS)
    assert rows[0] == Row("reviewed pictures", 0, 0)
    assert all(r.lr in (None, 0, Share(0, 0)) and r.cascade in (0, Share(0, 0)) for r in rows)


def test_decision_of_a_tier_outside_the_run_is_refused():
    with pytest.raises(ValueError, match="frontier"):
        score([picture(1, "logo", "pass_on", "remove", "frontier", None, frontier("logo", 0.9))], ["vlm"])


def test_picture_properties():
    p = picture(1, "other", "pass_on", "keep", "vlm", vlm("none", 0.9))
    assert (p.should_remove, p.lr_removes, p.removes, p.lr_agrees, p.cascade_agrees) == (True, False, False, False, False)
    p = picture(2, "none", "pass_on", "pass_on", "")
    assert (p.should_remove, p.lr_removes, p.removes, p.lr_agrees, p.cascade_agrees) == (False, False, False, True, True)


# ---------- answer store ----------


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_store_round_trip(tmp_path):
    path = tmp_path / "deeper" / "answers.jsonl"  # the folder is created
    with JsonlAnswers(path) as store:
        store.put("k1", Answer("logo", 0.1 + 0.2, "vlm", "small"))
        store.put("k2", Answer("none", 1, "frontier", "big"))
        assert store.get("k1") == Answer("logo", 0.1 + 0.2, "vlm", "small")
    with JsonlAnswers(path) as store:
        assert store.get("k1") == Answer("logo", 0.30000000000000004, "vlm", "small")
        assert store.get("k2") == Answer("none", 1.0, "frontier", "big")
        assert store.get("k3") is None
    assert [set(row) for row in lines(path)] == [{"key", "tier", "model", "label", "confidence"}] * 2


def test_store_later_line_wins(tmp_path):
    path = tmp_path / "answers.jsonl"
    with JsonlAnswers(path) as store:
        store.put("k1", Answer("logo", 0.5, "vlm", "small"))
        store.put("k1", Answer("decorative", 0.7, "vlm", "small"))
        assert store.get("k1").label == "decorative"
    with JsonlAnswers(path) as store:
        assert store.get("k1") == Answer("decorative", 0.7, "vlm", "small")


def test_store_cuts_a_half_written_line(tmp_path):
    path = tmp_path / "answers.jsonl"
    with JsonlAnswers(path) as store:
        store.put("k1", Answer("logo", 0.9, "vlm", "small"))
        store.put("k2", Answer("none", 0.8, "vlm", "small"))
    with path.open("a") as f:
        f.write('{"key": "k3", "lab')
    with JsonlAnswers(path) as store:
        assert store.get("k1").label == "logo" and store.get("k2").label == "none" and store.get("k3") is None
        store.put("k3", Answer("other", 0.6, "frontier", "big"))
    assert [row["key"] for row in lines(path)] == ["k1", "k2", "k3"]  # every line parses
    with JsonlAnswers(path) as store:
        assert store.get("k3") == Answer("other", 0.6, "frontier", "big")


def test_store_that_is_only_a_half_line_is_empty(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"key": "k1", "tier": "vlm", "model": "small", "label": "logo", "confidence": 0.9}')  # no newline
    with JsonlAnswers(path) as store:
        assert store.get("k1") is None
    assert path.read_bytes() == b""


@pytest.mark.parametrize("bad", [
    "not json SECRET_TEXT",
    '{"key": "SECRET_TEXT", "tier": "vlm", "model": "small", "label": "logo"}',
    '{"key": "SECRET_TEXT", "tier": "vlm", "model": "small", "label": "chart", "confidence": 0.9}',
    '{"key": "SECRET_TEXT", "tier": "vlm", "model": "small", "label": "logo", "confidence": 7}',
    '{"key": "SECRET_TEXT", "tier": "vlm", "model": "small", "label": "logo", "confidence": "0.9"}',
    '["SECRET_TEXT"]',
    "",
])  # fmt: skip
def test_store_refuses_an_edited_line(tmp_path, bad):
    path = tmp_path / "answers.jsonl"
    good = json.dumps({"key": "k1", "tier": "vlm", "model": "small", "label": "logo", "confidence": 0.9})
    content = f"{good}\n{bad}\n{good}\n"
    path.write_text(content)
    with pytest.raises(SystemExit) as raised:
        JsonlAnswers(path)
    message = str(raised.value.code)
    assert "line 2" in message
    assert "SECRET_TEXT" not in message and "chart" not in message
    assert path.read_text() == content  # nothing changed
    with JsonlAnswers(path.with_name("other.jsonl")):  # the lock of the refused file was released
        pass
    path.write_text(good + "\n")
    with JsonlAnswers(path) as store:
        assert store.get("k1") is not None


def test_store_is_locked_while_open(tmp_path):
    path = tmp_path / "answers.jsonl"
    first = JsonlAnswers(path)
    with pytest.raises(SystemExit, match="another run"):
        JsonlAnswers(path)
    first.put("k1", Answer("logo", 0.9, "vlm", "small"))
    first.close()
    with JsonlAnswers(path) as second:  # free again
        assert second.get("k1") is not None
    assert len(lines(path)) == 1


KILLED = """
import os, signal, sys
from pathlib import Path
from src.benchmark.cascade import JsonlAnswers
from src.cascade.types import Answer
store = JsonlAnswers(Path(sys.argv[1]))
for i in range(5):
    store.put(f"k{i}", Answer("logo", i / 10, "vlm", "small"))
os.kill(os.getpid(), signal.SIGKILL)
"""


def test_store_survives_sigkill(tmp_path):
    path = tmp_path / "answers.jsonl"
    result = subprocess.run([sys.executable, "-c", KILLED, str(path)], cwd=REPO, capture_output=True, timeout=60, check=False)
    assert result.returncode == -9, result.stderr.decode()
    with JsonlAnswers(path) as store:  # the dead process's lock is gone
        assert [store.get(f"k{i}") for i in range(5)] == [Answer("logo", i / 10, "vlm", "small") for i in range(5)]


# ---------- runs on documents ----------

REPORT_TRUTH = {**{f"#/pictures/{i}": "header_footer" for i in range(6)}, "#/pictures/6": "none"}
EXAMPLE_TRUTH = ["logo", "header_footer", "none", "none", "decorative", "logo", "none",
                 "none", "other", "none", "logo", "decorative", "none"]  # fmt: skip
EXAMPLE_RULES = ["remove"] * 3 + ["keep"] * 2 + ["pass_on"] * 9  # the 14th picture is unsure, but nobody reviewed it
VLM_SAYS = {6: ("logo", 0.9), 7: ("none", 0.95), 8: ("logo", 0.85), 9: ("none", 0.5), 10: ("logo", 0.6), 11: ("logo", 0.7),
            13: TierError("nonsense")}  # fmt: skip
FRONTIER_SAYS = {9: ("other", 0.9), 10: ("none", 0.7), 11: ("logo", 0.4), 13: ("none", 0.9)}
CALLS = ["asked_vlm", "solved_vlm", "failed_vlm", "asked_frontier", "solved_frontier", "failed_frontier", "remembered"]


def number(ref: str) -> int:
    return int(ref.rsplit("/", 1)[1])


def write_data(folder: Path, split: str, docs: dict[str, tuple[dict, dict[str, str]]]) -> dict[str, Path]:
    """A data folder with these documents, {name: (raw document, {picture: category})}, and the paths that run() takes."""
    raw, annotations = folder / "data" / "01_raw_docling", folder / "data" / "03_manual_refined" / "annotations"
    raw.mkdir(parents=True)
    annotations.mkdir(parents=True)
    for name, (doc, truth) in docs.items():
        (raw / f"{name}.json").write_text(json.dumps(doc))
        (annotations / f"{name}.json").write_text(json.dumps({"pictures": {ref: {"furniture": t} for ref, t in truth.items()}}))
    (folder / "splits.json").write_text(json.dumps({"dev": [], "test": [], split: list(docs)}))
    return {"data_dir": folder / "data", "splits_path": folder / "splits.json"}


def reports(folder: Path, split: str) -> dict[str, Path]:
    """The documents of tests/test_pipeline.py: 001_A_x and 002_B_x are the same report."""
    same = ("001_A_x", "002_B_x")
    return write_data(folder, split, {d: (report("Figure 1: " + ("Same map" if d in same else d)), REPORT_TRUTH) for d in DOCS})


@pytest.fixture
def example(tmp_path, monkeypatch) -> dict[str, Path]:
    """The worked example as two documents: pictures 1 to 7, and 8 to 14 of which the last one isn't reviewed."""
    docs = {}
    for name, first in (("007_Zinc_x", 1), ("008_Tin_x", 8)):
        text = re.sub(r"#/pictures/(\d+)", lambda m, first=first: f"#/pictures/{int(m[1]) + first}", json.dumps(report()))
        doc = json.loads(text)
        refs = [p["self_ref"] for p in doc["pictures"] if number(p["self_ref"]) <= 13]
        docs[name] = (doc, {ref: EXAMPLE_TRUTH[number(ref) - 1] for ref in refs})
    docs["008_Tin_x"][0]["pictures"][4]["image"] = None  # picture 12

    def fixed(model, rows):
        # p_top differs per picture, so that no two pictures are the same question
        return [{"ref": r["ref"], "page": r["page"], "rule": EXAMPLE_RULES[number(r["ref"]) - 1], "top": "logo",
                 "p_top": 0.3 + number(r["ref"]) / 100} for r in rows]

    monkeypatch.setattr(bench, "predict", fixed)
    return write_data(tmp_path, "test", docs)


def example_tiers() -> list[FakeTier]:
    return [FakeTier(lambda q: VLM_SAYS[number(q.ref)], name="vlm", model="small", min_conf=0.8),
            FakeTier(lambda q: FRONTIER_SAYS[number(q.ref)], name="frontier", model="big", min_conf=0.5)]


def asked(tier: FakeTier) -> list[int]:
    return [number(q.ref) for q in tier.questions]


def summary(out: Path, split: str = "test") -> dict[str, dict[str, str]]:
    with (out / f"cascade_{split}_summary.csv").open(newline="") as f:
        return {r["measure"]: r for r in csv.DictReader(f)}


def calls(out: Path) -> list[int]:
    rows = summary(out)
    return [int(rows[name]["cascade_count"]) for name in CALLS]


def test_the_worked_example_end_to_end(example, tmp_path, capsys):
    out, tiers = tmp_path / "out", example_tiers()
    rows = bench.run(**example, split="test", out_dir=out, tiers=tiers)
    assert rows == score(worked_example(), TIERS)
    s = summary(out)
    numbers = {m: tuple(r[k] for k in ("lr_count", "lr_total", "cascade_count", "cascade_total")) for m, r in s.items()}
    assert {m: n for m, n in numbers.items() if m not in CALLS} == {
        "reviewed pictures": ("13", "", "13", ""),
        "decided by logistic regression": ("5", "", "5", ""),
        "decided by vlm": ("", "", "3", ""),
        "decided by frontier": ("", "", "3", ""),
        "stayed unsure, kept": ("8", "", "2", ""),
        "of which without an image": ("1", "", "1", ""),
        "agreement with the reviewers, all": ("7", "13", "8", "13"),
        "agreement, decided by logistic regression": ("3", "5", "3", "5"),
        "agreement, decided by vlm": ("", "", "2", "3"),
        "agreement, decided by frontier": ("", "", "3", "3"),
        "agreement, stayed unsure": ("4", "8", "0", "2"),
        "agreement, escalated pictures only": ("4", "8", "5", "8"),
        "real figures removed (of the real figures)": ("1", "6", "2", "6"),
        "furniture left in (of the furniture)": ("5", "7", "3", "7"),
        "VLM and frontier give the same decision": ("", "", "1", "3"),
    }
    assert calls(out) == [7, 3, 1, 4, 3, 0, 0]
    assert asked(tiers[0]) == [6, 7, 8, 9, 10, 11, 13] and asked(tiers[1]) == [9, 10, 11, 13]  # never 12 or 14
    by_picture = (out / "cascade_test_pictures.csv").read_bytes()
    with (out / "cascade_test_pictures.csv").open(newline="") as f:
        assert [number(r["ref"]) for r in csv.DictReader(f)] == list(range(1, 14))

    printed = capsys.readouterr().out
    assert printed.startswith("Cascade benchmark, split = test: 2 documents, 13 reviewed pictures\n  tier vlm (small, min_conf 0.8)\n")
    assert "8/13 (61.5 %)" in printed and "vlm: asked 7, solved 3, failed 1" in printed
    assert "target" not in printed.replace(str(out), "")
    assert not [x for x in printed.splitlines() if "96" in x and not x.startswith("[csv] ")]

    # The second run only asks again what failed.
    tiers = example_tiers()
    assert bench.run(**example, split="test", out_dir=out, tiers=tiers) == rows
    assert asked(tiers[0]) == [13] and asked(tiers[1]) == []
    assert calls(out) == [1, 3, 1, 0, 3, 0, 10]
    assert (out / "cascade_test_pictures.csv").read_bytes() == by_picture


def test_the_answer_file_holds_no_report_text(example, tmp_path):
    bench.run(**example, split="test", out_dir=tmp_path / "out", tiers=example_tiers())
    stored = (tmp_path / "out" / "cascade_answers.jsonl").read_text()
    assert len(stored.splitlines()) == 10
    texts = [t["text"] for t in report()["texts"]]
    assert texts and not [t for t in (*texts, "Property map", "007", "008", "Zinc", "Tin", "pictures/") if t in stored]


def test_interrupted_run_goes_on_where_it_stopped(example, tmp_path):
    def interrupted(question):
        if len(vlm.questions) == 4:
            raise KeyboardInterrupt
        return VLM_SAYS[number(question.ref)]

    vlm = FakeTier(interrupted, name="vlm", model="small", min_conf=0.8)
    out, undisturbed = tmp_path / "out", tmp_path / "undisturbed"
    with pytest.raises(KeyboardInterrupt):
        bench.run(**example, split="test", out_dir=out, tiers=[vlm, example_tiers()[1]])
    assert [p.name for p in out.iterdir()] == ["cascade_answers.jsonl"]

    tiers = example_tiers()
    bench.run(**example, split="test", out_dir=out, tiers=tiers)
    bench.run(**example, split="test", out_dir=undisturbed, tiers=example_tiers())
    assert asked(tiers[0]) == [9, 10, 11, 13] and asked(tiers[1]) == [9, 10, 11, 13]
    assert calls(out) == [4, 3, 1, 4, 3, 0, 3]
    pictures = "cascade_test_pictures.csv"
    assert (out / pictures).read_bytes() == (undisturbed / pictures).read_bytes()
    this_run = ("asked_vlm", "remembered")  # what was asked before the interruption is remembered now
    assert {m: r for m, r in summary(out).items() if m not in this_run} == {
        m: r for m, r in summary(undisturbed).items() if m not in this_run}


def test_second_run_on_the_same_out_is_refused_while_the_first_is_open(example, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "models_for", lambda *a: pytest.fail("trained"))
    tiers = example_tiers()
    with JsonlAnswers(tmp_path / "out" / "cascade_answers.jsonl"), pytest.raises(SystemExit, match="another run"):
        bench.run(**example, split="test", out_dir=tmp_path / "out", tiers=tiers)
    assert not tiers[0].questions


# ---------- models ----------


def spy_on_models(monkeypatch) -> dict[str, Model]:
    """{document: the model it was scored with}, filled by the run."""
    used, collect = {}, bench.collect
    monkeypatch.setattr(bench, "collect", lambda name, doc, model, *rest: used.update({name: model}) or collect(name, doc, model, *rest))
    return used


def test_dev_documents_get_models_that_never_saw_their_company(tmp_path, monkeypatch):
    used = spy_on_models(monkeypatch)
    bench.run(**reports(tmp_path, "dev"), split="dev", out_dir=tmp_path / "out", tiers=[FakeTier(TierError("no"))])
    assert {d: m.training_docs for d, m in used.items()} == {
        "001_A_x": ["003_C_x", "004_D_x"], "001_A_y": ["003_C_x", "004_D_x"], "002_B_x": ["003_C_x", "004_D_x"],
        "003_C_x": ["001_A_x", "001_A_y", "002_B_x", "004_D_x"], "004_D_x": ["001_A_x", "001_A_y", "002_B_x", "003_C_x"],
    }  # fmt: skip
    assert summary(tmp_path / "out", "dev")["reviewed pictures"]["lr_count"] == "35"


def test_test_documents_get_the_trained_model_and_the_decisions_of_the_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.filtering, "fit", lambda *a, **k: pytest.fail("trained on test"))
    used = spy_on_models(monkeypatch)
    data = reports(tmp_path, "test")
    bench.run(**data, split="test", out_dir=tmp_path / "out", tiers=[FakeTier(TierError("no"))])
    models = Models.load()
    assert list(used) == DOCS and all(m == models.figures for m in used.values())
    with (tmp_path / "out" / "cascade_test_pictures.csv").open(newline="") as f:
        removed = {(r["doc"], r["ref"]) for r in csv.DictReader(f) if r["lr_removes"] == "1"}
    expected = set()
    for d in DOCS:
        out, _ = clean(json.loads((data["data_dir"] / "01_raw_docling" / f"{d}.json").read_text()), models)
        expected |= {(d, p["self_ref"]) for p in out["pictures"] if p["content_layer"] == "furniture"}
    assert removed == expected and len(expected) == 30


# ---------- pictures that the logistic regression doesn't see ----------


def test_picture_without_a_position_and_picture_that_is_already_furniture():
    """clean() leaves both as they are: the first stays in, the second stays out. No tier is asked."""
    doc = report()
    doc["pictures"][0]["prov"] = []
    doc["pictures"][1]["content_layer"] = "furniture"
    tier, store = FakeTier(("logo", 0.9)), Memory()
    truth = {"#/pictures/0": "logo", "#/pictures/1": "logo"}
    pictures, counts = bench.collect("doc_a", doc, Models.load().figures, truth, Cascade([tier], store), store)
    assert [(p.page, p.lr_rule, p.lr_top, p.lr_p_top, p.rule, p.tier) for p in pictures] == [
        (None, "keep", "", 0.0, "keep", "lr"), (2, "remove", "", 0.0, "remove", "lr")]
    assert not tier.questions and not any(counts.values())


def test_reviewed_picture_that_is_not_in_the_document_stops_before_a_call():
    tier, store = FakeTier(("logo", 0.9)), Memory()
    with pytest.raises(SystemExit, match="doc_a: reviewed picture #/pictures/99 is not in the document"):
        bench.collect("doc_a", report(), Models.load().figures, {"#/pictures/99": "logo"}, Cascade([tier], store), store)
    assert not tier.questions


def test_frontier_answer_from_an_earlier_run_does_not_count_when_the_vlm_decides(example, tmp_path):
    """The store still has the frontier's answer, but this cascade never got to the frontier."""
    out = tmp_path / "out"
    bench.run(**example, split="test", out_dir=out, tiers=example_tiers())
    tiers = example_tiers()
    tiers[0].min_conf = 0.0
    rows = {r.measure: r for r in bench.run(**example, split="test", out_dir=out, tiers=tiers)}
    assert rows["decided by vlm"].cascade == 6 and rows["decided by frontier"].cascade == 1
    assert rows["VLM and frontier give the same decision"].cascade == Share(0, 0)


# ---------- missing data, no tiers ----------


def test_missing_data_is_a_message_before_anything_else(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "load_tiers", lambda: pytest.fail("tiers loaded"))
    monkeypatch.setattr(Settings, "load", lambda *a, **k: pytest.fail("settings read"))
    monkeypatch.setattr(bench, "models_for", lambda *a: pytest.fail("trained"))
    data, out = reports(tmp_path, "test"), tmp_path / "out"
    raw = data["data_dir"] / "01_raw_docling"

    def message(split: str = "test", **changed) -> str:
        with pytest.raises(SystemExit) as raised:
            bench.run(**{**data, **changed}, split=split, out_dir=out)
        assert not out.exists()
        text = str(raised.value.code)
        assert "\n" not in text
        return text

    assert "splits file not found" in message(splits_path=tmp_path / "no.json")
    assert "no reviewed picture" in message("dev")  # an empty split
    monkeypatch.setattr(bench, "MODEL_FILE", tmp_path / "filter_v1.json")
    assert "trained model not found" in message()
    for d in DOCS:
        (data["data_dir"] / "03_manual_refined" / "annotations" / f"{d}.json").write_text('{"pictures": {"#/pictures/0": {}}}')
    assert "no reviewed picture" in message()
    for d in DOCS[:4]:
        (raw / f"{d}.json").unlink()
    text = message()
    assert "4 documents" in text and all(d in text for d in DOCS[:3]) and DOCS[3] not in text
    (raw / f"{DOCS[4]}.json").unlink()
    raw.rmdir()
    text = message()
    assert str(raw) in text and "raw Docling JSONs with their images" in text and "--data" in text


def test_no_tier_is_a_message(example, tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "load", lambda *a, **k: Settings(vlm_enabled=False, frontier_enabled=False))
    for tiers in (None, []):
        with pytest.raises(SystemExit, match="set VLM_ENABLED or FRONTIER_ENABLED to true"):
            bench.run(**example, split="test", out_dir=tmp_path / "out", tiers=tiers)
    assert not (tmp_path / "out").exists()


def test_tiers_come_from_the_settings(monkeypatch):
    monkeypatch.setattr(Settings, "load", lambda *a, **k: Settings(vlm_model="some-model", vlm_min_conf=0.7))
    [tier] = bench.load_tiers()
    assert (tier.name, tier.model, tier.min_conf) == ("vlm", "some-model", 0.7)


# ---------- a real tier on a broken server ----------


@pytest.mark.parametrize("reply", [(503, b"{}"), (200, b"{}", 60)], ids=["503", "hangs"])
def test_broken_server_keeps_the_pictures_and_no_password_leaks(example, tmp_path, capsys, caplog, reply):
    caplog.set_level(logging.INFO)
    out = tmp_path / "out"
    with fake_server(lambda request: reply) as server:
        settings = Settings(vlm_url=server.url.replace("http://", "http://user:secretpw@"), vlm_timeout_s=0.2)
        rows = {r.measure: r for r in bench.run(**example, split="test", out_dir=out, tiers=[VlmTier(settings)])}
        assert len(server.requests) == 5  # 2 in the first document, then given up after 3 in the second
    assert rows["decided by vlm"].cascade == 0 and rows["agreement, decided by vlm"].cascade == Share(0, 0)
    assert rows["stayed unsure, kept"] == Row("stayed unsure, kept", 8, 8)
    printed = capsys.readouterr()
    assert "gave no answer" in caplog.text
    written = "".join(p.read_text() for p in out.iterdir())
    logged = "".join(f"{r.getMessage()} {r.args} {r.exc_info}" for r in caplog.records)
    assert len(list(out.iterdir())) == 3 and "secretpw" not in printed.out + printed.err + caplog.text + logged + written


# ---------- command line ----------


def command(monkeypatch, *args) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark", *map(str, args)])
    cli.main()


def test_command_line(tmp_path, monkeypatch, capsys):
    data, out = reports(tmp_path, "test"), tmp_path / "out"
    paths = ("--data", data["data_dir"], "--splits", data["splits_path"], "--out", out)
    monkeypatch.setattr(bench, "load_tiers", lambda: [FakeTier(("logo", 0.9))])
    command(monkeypatch, "cascade", "--split", "test", *paths)
    assert "agreement with the reviewers, all" in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == ["cascade_answers.jsonl", "cascade_test_pictures.csv", "cascade_test_summary.csv"]
    command(monkeypatch, "figures", "--split", "test", "--stage", "01_raw_docling", *paths)
    assert "35 reviewed pictures" in capsys.readouterr().out


def test_command_line_defaults(monkeypatch, capsys):
    given = {}
    monkeypatch.setattr(bench, "run", lambda **kwargs: given.update(kwargs))
    command(monkeypatch, "cascade")
    assert given == {"data_dir": REPO / "benchmark_data", "splits_path": REPO / "splits.json", "split": "dev",
                     "out_dir": REPO / "results" / "cascade"}
    for wrong in (("--split", "all"), ("--stage", "x"), ("--gt", "x")):
        with pytest.raises(SystemExit) as raised:
            command(monkeypatch, "cascade", *wrong)
        assert raised.value.code == 2
    capsys.readouterr()


def test_the_other_benchmarks_do_not_import_the_cascade():
    code = ("import sys, src.benchmark.__main__\n"
            "print([m for m in ('src.cascade', 'src.config', 'httpx', 'anthropic', 'dotenv') if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60, check=False)
    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr
