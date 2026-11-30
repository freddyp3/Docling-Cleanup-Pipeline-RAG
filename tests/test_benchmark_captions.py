import csv
import json
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from src.benchmark.captions import OUTCOMES, run
from src.review_tool.export import export_docling

# ---------- helpers ----------


def text(i: int, s: str) -> dict:
    return {"self_ref": f"#/texts/{i}", "label": "caption", "text": s, "orig": s}


def picture(i: int, captions=(), page: int = 1) -> dict:
    return {
        "self_ref": f"#/pictures/{i}",
        "content_layer": "body",
        "captions": [{"$ref": f"#/texts/{c}"} for c in captions],
        "prov": [{"page_no": page}],
    }


def write_doc(data: Path, stage: str, doc: str, texts: list[dict], pictures: list[dict]) -> None:
    (data / stage).mkdir(parents=True, exist_ok=True)
    (data / stage / f"{doc}.json").write_text(json.dumps({"texts": texts, "pictures": pictures}))


def write_gt(data: Path, doc: str, entries: dict[int, dict]) -> None:
    d = data / "03_manual_refined" / "annotations"
    d.mkdir(parents=True, exist_ok=True)
    pics = {f"#/pictures/{i}": e for i, e in entries.items()}
    (d / f"{doc}.json").write_text(json.dumps({"doc": doc, "base": "02_post_processed", "pictures": pics}))


BASE_TEXTS = [
    text(0, "Figure 1 A"),
    text(1, "Figure 2 B"),
    text(2, "Figure 2 B"),  # same text as #/texts/1, different ID
    text(3, "part a"),
    text(4, "part b"),
    text(5, "Gold"),  # an existing 02 block with the same text as a typed caption
]

# 02 captions per picture (also the GT where the annotation isn't fixed)
BASE_CAPTIONS = {0: [0], 1: [1], 2: [], 3: [3], 4: [3], 5: [], 6: [1], 7: [1], 8: [], 9: [], 10: [1]}

GT = {
    0: {"furniture": "none", "caption_verdict": "correct"},  # GT [t0]
    1: {"furniture": "none", "caption_verdict": "correct"},  # GT [t1]
    2: {"furniture": "none", "caption_verdict": "intended"},  # GT none
    3: {"furniture": "none", "caption_verdict": "incorrect", "captions": [], "fixed": True},  # GT none
    4: {"furniture": "none", "caption_verdict": "incorrect", "captions": ["#/texts/3", "#/texts/4"], "fixed": True},
    5: {"furniture": "none", "caption_verdict": "missing", "captions": [], "caption_text": "Figure 9  Typed Caption", "fixed": True},
    6: {"furniture": "none", "caption_verdict": "incorrect", "captions": ["#/texts/1"], "caption_text": "Silver panel", "fixed": True},
    7: {"furniture": "logo"},  # furniture: not scored
    8: {"note": "touched, no furniture decision"},  # unreviewed: not scored
    9: {"furniture": "none", "caption_verdict": "missing", "captions": [], "caption_text": "Gold", "fixed": True},
    10: {"furniture": "none", "caption_verdict": "correct"},  # GT [t1]
}

# A method: keeps Docling's text IDs and appends new blocks (6, 7).
METHOD_TEXTS = BASE_TEXTS + [text(6, "  figure 9 TYPED   caption "), text(7, "SILVER\npanel")]
METHOD_CAPTIONS = {
    0: [0],  # correct
    1: [2],  # same text, different ID -> wrong
    2: [],  # correct_none
    3: [3],  # extra
    4: [4, 3],  # order swapped -> wrong
    5: [6],  # typed caption matched by a new block, case / space differences -> correct
    6: [1, 7],  # refs + typed part as a new block -> correct
    7: [],
    8: [3],  # unreviewed, ignored
    9: [5],  # existing 02 block with the typed text, not a new block -> wrong
    10: [],  # missing
}


def pictures_from(captions: dict[int, list[int]]) -> list[dict]:
    return [picture(i, c, page=i + 1) for i, c in sorted(captions.items())]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    write_doc(tmp_path, "02_post_processed", "d1", BASE_TEXTS, pictures_from(BASE_CAPTIONS))
    write_doc(tmp_path, "method", "d1", METHOD_TEXTS, pictures_from(METHOD_CAPTIONS))
    write_gt(tmp_path, "d1", GT)
    # d2 (test split): one scored picture
    write_doc(tmp_path, "02_post_processed", "d2", [text(0, "Fig")], [picture(0, [0])])
    write_doc(tmp_path, "method", "d2", [text(0, "Fig")], [picture(0, [0])])
    write_gt(tmp_path, "d2", {0: {"furniture": "none", "caption_verdict": "correct"}})
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["d1"], "test": ["d2"]}))
    return tmp_path


def go(data: Path, split="dev", stages=("02_post_processed", "method"), log=lambda *_: None):
    return run(data, data / "splits.json", split, list(stages), data / "out", log=log)


def outcomes(result) -> dict[int, str]:
    return {int(p.picture.rsplit("/", 1)[1]): p.outcome for p in result.pictures}


# ---------- synthetic tests ----------


def test_method_outcomes_per_picture(data):
    _, method = go(data)
    assert outcomes(method) == {
        0: "correct",
        1: "wrong",  # same text under a different ID
        2: "correct_none",
        3: "extra",
        4: "wrong",  # [a, b] vs [b, a]
        5: "correct",  # typed caption matched by a new block, case and spaces ignored
        6: "correct",
        9: "wrong",  # typed text only matches new blocks
        10: "missing",
    }
    assert method.overall.counts == Counter(correct=3, wrong=3, missing=1, extra=1, correct_none=1)
    assert method.overall.accuracy == pytest.approx(4 / 9)


def test_02_outcomes_typed_caption_without_new_block(data):
    base, _ = go(data)
    assert outcomes(base) == {
        0: "correct",
        1: "correct",
        2: "correct_none",
        3: "extra",
        4: "wrong",
        5: "missing",  # typed caption only, 02 has nothing
        6: "wrong",  # GT refs match, typed part has no block
        9: "missing",
        10: "correct",
    }


def test_extra_block_after_matching_refs_without_typed_caption_is_wrong(data):
    write_doc(data, "more", "d1", METHOD_TEXTS, pictures_from({**BASE_CAPTIONS, 0: [0, 6]}))
    (more,) = go(data, stages=["more"])
    assert outcomes(more)[0] == "wrong"


def test_furniture_and_unreviewed_are_not_scored(data):
    base, method = go(data)
    scored = {7, 8} & set(outcomes(base))
    assert not scored
    assert base.overall.n == method.overall.n == 9


def test_split_selects_docs(data):
    (m,) = go(data, split="test", stages=["method"])
    assert set(m.by_doc) == {"d2"} and m.overall.counts == Counter(correct=1)
    (m,) = go(data, split="all", stages=["method"])
    assert set(m.by_doc) == {"d1", "d2"} and m.overall.n == 10


def test_renumbered_texts_stop_the_run(data):
    texts = [text(0, "Figure 2 B"), text(1, "Figure 1 A")] + BASE_TEXTS[2:]
    write_doc(data, "renum", "d1", texts, pictures_from({**BASE_CAPTIONS, 0: [1]}))
    with pytest.raises(SystemExit, match="different text"):
        go(data, stages=["renum"])


def test_caption_ref_missing_from_stage_texts_stops_the_run(data):
    write_doc(data, "broken", "d1", BASE_TEXTS, pictures_from({**BASE_CAPTIONS, 0: [42]}))
    with pytest.raises(SystemExit, match="not a text in the file"):
        go(data, stages=["broken"])


def test_missing_picture_in_prediction_errors(data):
    write_doc(data, "short", "d1", BASE_TEXTS, [picture(0, [0])])
    with pytest.raises(SystemExit, match="not in prediction"):
        go(data, stages=["short"])


def test_accented_doc_name_is_found_in_its_split(tmp_path):
    name = "000000001_Corporation_Minière_Exemple"
    nfd, nfc = unicodedata.normalize("NFD", name), unicodedata.normalize("NFC", name)
    assert nfd != nfc
    # As in the real data: splits.json and the stage files decomposed, the annotation file composed.
    write_doc(tmp_path, "02_post_processed", nfd, [text(0, "Figure 1")], [picture(0, [0])])
    write_gt(tmp_path, nfc, {0: {"furniture": "none", "caption_verdict": "correct"}})
    (tmp_path / "splits.json").write_text(json.dumps({"dev": [nfd], "test": []}))
    (r,) = go(tmp_path, stages=["02_post_processed"])
    assert r.overall.counts == Counter(correct=1)
    assert list(r.by_doc) == [nfc]


def test_csvs_match_results_and_printed_table(data):
    lines: list[str] = []
    base, method = go(data, log=lines.append)
    out = data / "out"
    summary = list(csv.DictReader((out / "captions_dev_summary.csv").open()))
    assert [r["stage"] for r in summary] == ["02_post_processed", "method"]
    for row, res in zip(summary, (base, method)):
        assert int(row["n"]) == res.overall.n
        assert {o: int(row[o]) for o in OUTCOMES} == {o: res.overall.counts[o] for o in OUTCOMES}
        assert float(row["accuracy"]) == pytest.approx(res.overall.accuracy)
        printed = next(line for line in lines if line.startswith(res.stage + " "))
        assert printed.split()[1:] == [row["n"], *(row[o] for o in OUTCOMES), f"{float(row['accuracy']):.3f}"]
    by_doc = list(csv.DictReader((out / "captions_dev_by_doc.csv").open()))
    assert [(r["stage"], r["doc"], r["n"]) for r in by_doc] == [("02_post_processed", "d1", "9"), ("method", "d1", "9")]
    by_pic = list(csv.DictReader((out / "captions_dev_by_picture.csv").open()))
    assert len(by_pic) == 18
    row = next(r for r in by_pic if r["stage"] == "method" and r["picture"] == "#/pictures/6")
    assert row == {
        "stage": "method",
        "doc": "d1",
        "page": "7",
        "picture": "#/pictures/6",
        "gt_refs": "#/texts/1 typed",
        "gt_text": "Figure 2 B | Silver panel",
        "pred_refs": "#/texts/1 #/texts/7",
        "pred_text": "Figure 2 B | SILVER\npanel",
        "outcome": "correct",
    }


def test_runs_are_deterministic(data):
    go(data)
    first = {p.name: p.read_bytes() for p in (data / "out").glob("*.csv")}
    go(data)
    assert {p.name: p.read_bytes() for p in (data / "out").glob("*.csv")} == first
