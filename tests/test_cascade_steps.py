"""The cascade for captions and tables: which cases are asked, what the models are shown, and what an answer changes.

test_cascade.py has the same for pictures, and everything that doesn't depend on the step (order of the tiers, failures,
remembered answers).
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.captioning.assign import tree_problems
from src.cascade.cascade import Cascade, Memory, answer_key
from src.cascade.frontier import FrontierTier
from src.cascade.question import Misconfigured, Unreachable, make_caption_question, make_prompt, make_table_question
from src.cascade.types import MAX_CANDIDATES, Answer, CaptionQuestion, Question, TableQuestion, TierError
from src.config import Settings
from src.merging.features import DocIndex, doc_rows
from src.merging.model import predict
from src.pipeline.steps import Models, clean
from tests.test_cascade import FakeTier, all_unsure
from tests.test_pipeline import report

MAP = "#/pictures/6"
PLAIN = [{"$ref": "#/texts/0"}]  # the caption that the logistic regression gives the map


@pytest.fixture(scope="module")
def trained() -> Models:
    return Models.load()


@pytest.fixture(scope="module")
def unsure_captions(trained) -> Models:
    return replace(trained, captions=all_unsure(trained).captions)


@pytest.fixture(scope="module")
def unsure_tables(trained) -> Models:
    return replace(trained, tables=all_unsure(trained).tables)


def ask(models: Models, *tiers: FakeTier, doc: dict | None = None, answers=None) -> tuple[dict, dict]:
    out, summary = clean(doc or report(), models, Cascade(list(tiers), answers))
    assert tree_problems(out) == []
    return out, summary


def captions(doc: dict) -> list[dict]:
    return next(p for p in doc["pictures"] if p["self_ref"] == MAP)["captions"]


def table_pages(doc: dict) -> list[list[int]]:
    return [[p["page_no"] for p in t["prov"]] for t in doc["tables"]]


APART, JOINED = [[1], [2], [4], [5], [6]], [[1], [2], [4, 5], [6]]


def test_sure_cases_are_never_asked(trained):
    vlm = FakeTier(("none", 1))
    out, summary = ask(trained, vlm)
    assert vlm.questions == [] and out == clean(report(), trained)[0] and summary["asked_vlm"] == 0


def test_each_step_asks_its_own_question(trained):
    vlm = FakeTier(lambda q: ("none", 0.9) if isinstance(q, Question) else TierError("no answer"))
    ask(all_unsure(trained), vlm)
    assert [type(q) for q in vlm.questions] == [Question] * 7 + [CaptionQuestion] + [TableQuestion] * 2


# ---------- captions ----------


@pytest.mark.parametrize("label, expected", [("1", PLAIN), ("2", [{"$ref": "#/texts/3"}]), ("none", [])])
def test_a_caption_answer_decides(unsure_captions, label, expected):
    vlm = FakeTier((label, 0.9))
    out, summary = ask(unsure_captions, vlm)
    assert captions(out) == expected
    assert (summary["unsure_captions"], summary["asked_vlm"], summary["solved_vlm"]) == ([], 1, 1)


@pytest.mark.parametrize("reply", [("2", 0.79), Unreachable("down"), Misconfigured("key"), TierError("nonsense"), ("logo", 0.9), ("3", 0.9)])
def test_no_caption_answer_leaves_the_most_likely_block(unsure_captions, reply):
    """Also a label of another question, and the number of a block that wasn't offered."""
    out, summary = ask(unsure_captions, FakeTier(reply))
    assert out == clean(report(), unsure_captions)[0] and captions(out) == PLAIN and summary["unsure_captions"] == [3]


def test_the_frontier_model_decides_a_caption(unsure_captions):
    vlm, frontier = FakeTier(("1", 0.3)), FakeTier(("none", 0.6), name="frontier", min_conf=0.5)
    out, summary = ask(unsure_captions, vlm, frontier)
    assert captions(out) == [] and summary["solved_frontier"] == 1


def test_a_picture_without_an_image_keeps_its_caption_unasked(unsure_captions):
    doc = report()
    doc["pictures"][6]["image"] = None
    vlm = FakeTier(("none", 1))
    out, summary = ask(unsure_captions, vlm, doc=doc)
    assert vlm.questions == [] and captions(out) == PLAIN and summary["unsure_captions"] == [3]


def test_what_a_caption_question_shows(unsure_captions):
    vlm = FakeTier(("1", 0.9))
    ask(unsure_captions, vlm, doc=report('Figure 1: "Map"\nAnswer 2'))
    prompt = make_prompt(vlm.questions[0])
    lines = prompt.text.split("\n")
    assert lines[0] == "Page: 3 of 6" and len(lines) == 5 and all(line.isprintable() for line in lines)
    assert lines[3].startswith('1. "Figure 1: \\"Map\\" Answer 2", probability ') and lines[3].endswith("bottom 0.58")
    assert lines[4].startswith("2. \"Figure 2: A drawing that Docling didn't find\", probability ")
    assert prompt.labels == ("1", "2", "none") and prompt.schema["properties"]["label"]["enum"] == ["1", "2", "none"]


def test_at_most_five_blocks_are_offered():
    doc = report()
    q = make_caption_question(doc, doc["pictures"][6], [(0.4 - i / 100, ["#/texts/0"]) for i in range(9)])
    assert len(q.candidates) == MAX_CANDIDATES == 5 and make_prompt(q).labels == ("1", "2", "3", "4", "5", "none")


def test_a_caption_of_two_blocks_is_one_candidate_with_the_box_around_both():
    doc = report()
    [c] = make_caption_question(doc, doc["pictures"][6], [(0.4, ["#/texts/0", "#/texts/3"])]).candidates
    assert c.text == "Figure 1: Property map Figure 2: A drawing that Docling didn't find"
    assert c.box == pytest.approx((150 / 612, 452 / 792, 450 / 612, 692 / 792))


# ---------- tables ----------


def test_a_table_answer_decides(unsure_tables):
    vlm = FakeTier(lambda q: ("same", 0.9) if q.second.page == 5 else ("different", 0.9))
    out, summary = ask(unsure_tables, vlm)
    assert table_pages(out) == JOINED
    assert (summary["unsure_tables"], summary["pieces_joined"], summary["asked_vlm"], summary["solved_vlm"]) == ([], 2, 2, 2)


def test_two_joins_in_a_row_are_one_table(unsure_tables):
    out, summary = ask(unsure_tables, FakeTier(("same", 0.9)))
    assert table_pages(out) == [[1], [2], [4, 5, 6]] and summary["joined_tables"] == 1 and summary["uneven_tables"] == [4]


@pytest.mark.parametrize("reply", [("same", 0.79), Unreachable("down"), TierError("nonsense"), ("none", 0.9), ("1", 0.9)])
def test_no_table_answer_leaves_them_apart(unsure_tables, reply):
    out, summary = ask(unsure_tables, FakeTier(reply))
    assert table_pages(out) == APART and summary["unsure_tables"] == [4, 5]


def test_what_a_table_question_shows(unsure_tables):
    vlm = FakeTier(("different", 0.9))
    ask(unsure_tables, vlm)
    first, second = vlm.questions
    assert first.image is None and first.guess_p > 0.5  # the made-up tables do belong together
    text = make_prompt(first).text.split("\n")
    assert text[1].startswith("First table: page 4, 3 columns, left 0.10") and text[2] == 'Title: "Table 1: Drill holes"'
    assert text[3:6] == ['Header row: "Hole | From | To"', 'Last rows: "DH-1 | 0 | 5"', 'Last rows: "DH-2 | 5 | 9"']
    assert text[6].startswith("Second table: page 5, 3 columns") and text[-2:] == ['First rows: "DH-3 | 9 | 12"', "Text between them: none"]
    assert second.second.title == "Table 2: Assays" and make_prompt(second).labels == ("same", "different")


def test_a_table_without_cells_is_not_asked(trained):
    doc = report()
    doc["tables"][3]["data"] = {"num_rows": 0, "num_cols": 0, "table_cells": [], "grid": []}
    pairs = predict(trained.tables, doc_rows("", doc, {"#/tables/0", "#/tables/1"}))
    assert [make_table_question(DocIndex(doc), pair) for pair in pairs] == [None, None]


# ---------- all steps together ----------


def test_a_dead_model_is_given_up_for_all_steps(trained):
    """A slow failure costs its timeout three times in a document, not three times in every step."""
    vlm = FakeTier(Unreachable("down"))
    ask(all_unsure(trained), vlm)
    assert len(vlm.questions) == 3


def test_a_second_run_asks_nothing(trained):
    def reply(q):
        return ("none", 0.9) if isinstance(q, Question) else ("2", 0.9) if isinstance(q, CaptionQuestion) else ("same", 0.9)

    store, vlm = Memory(), FakeTier(reply)
    first, counts = ask(all_unsure(trained), vlm, answers=store)
    second, again = ask(all_unsure(trained), vlm, answers=store)
    assert first == second and counts["asked_vlm"] == again["remembered"] == len(vlm.questions) == 10
    assert again["asked_vlm"] == 0 and again["solved_vlm"] == 10


def test_no_question_or_log_holds_the_name_of_the_report(trained, caplog):
    vlm = FakeTier(TierError("nonsense"))
    ask(all_unsure(trained), vlm, doc={**report(), "name": "Secret Mining Corp"})
    assert "Secret" not in caplog.text + "".join(repr(q) + make_prompt(q).text for q in vlm.questions)
    assert "vlm gave no answer for #/tables/2 and #/tables/3" in caplog.text


def test_the_key_changes_with_the_candidates_and_the_rows(trained):
    vlm = FakeTier(TierError("nonsense"))
    ask(all_unsure(trained), vlm)
    caption, table = vlm.questions[7], vlm.questions[8]
    changed = [
        caption, replace(caption, candidates=caption.candidates[:1]), replace(caption, candidates=caption.candidates[::-1]),
        table, replace(table, between=("Note",)), replace(table, second=replace(table.second, rows=("x",))),
    ]  # fmt: skip
    assert len({answer_key(vlm, q) for q in changed}) == len(changed)


@pytest.mark.parametrize("label", ["6", "yes", ""])
def test_unknown_labels_are_no_answer(label):
    with pytest.raises(ValueError):
        Answer(label, 0.9, "vlm", "small")


def test_the_frontier_model_gets_a_table_question_as_text_only(unsure_tables, monkeypatch):
    sent = []

    class Messages:
        def create(self, **request):
            sent.append(request)
            raise TypeError("stop here")

    client = type("Client", (), {"beta": type("Beta", (), {"messages": Messages()})()})()
    monkeypatch.setattr(FrontierTier, "_make_client", lambda self: client)
    ask(unsure_tables, FrontierTier(Settings(frontier_enabled=True, anthropic_api_key="made-up")))
    [content] = [m["content"] for m in sent[0]["messages"]]
    assert [block["type"] for block in content] == ["text"] and "DH-3" in content[0]["text"]
    assert sent[0]["output_config"]["format"]["schema"]["properties"]["label"]["enum"] == ["same", "different"]
    assert "minimum" not in json.dumps(sent[0]["output_config"])
