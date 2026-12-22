"""The cascade for captions and tables: which cases are asked, what the models are shown, and what an answer changes.

test_cascade.py has the same for pictures, and everything that doesn't depend on the step (order of the tiers, failures,
remembered answers).
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.captioning.assign import tree_problems
from src.cascade.cascade import CAPTION_BELOW, CAPTION_FROM, TABLE_BELOW, TABLE_FROM, Cascade, Memory, answer_key
from src.cascade.frontier import FrontierTier
from src.cascade.question import CaptionIndex, Misconfigured, Unreachable, make_caption_question, make_prompt, make_table_question
from src.cascade.types import MAX_CANDIDATES, Answer, CaptionQuestion, Question, TableQuestion, TierError
from src.cascade.vlm import VlmTier
from src.config import Settings
from src.merging.features import DocIndex, doc_rows
from src.merging.model import predict
from src.pipeline.steps import Models, clean
from tests.test_cascade import FakeTier, all_unsure
from tests.test_pipeline import linked_report, report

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
    out, summary = ask(trained, vlm, doc=linked_report())
    assert vlm.questions == [] and out == clean(linked_report(), trained)[0] and summary["asked_vlm"] == 0


def test_each_step_asks_its_own_question(trained):
    vlm = FakeTier(lambda q: ("none", 0.9) if isinstance(q, Question) else TierError("no answer"))
    ask(all_unsure(trained), vlm)
    assert [type(q) for q in vlm.questions] == [Question] * 7 + [CaptionQuestion] + [TableQuestion] * 2


def confirming(*replies) -> FakeTier:
    vlm = FakeTier(*replies)
    vlm.only_confirms = True
    return vlm


@pytest.mark.parametrize("step, label, frontier_asked", [
    ("captions", "1", 0), ("captions", "none", 1),  # the logistic regression gives the map its block
    ("tables", "different", 0), ("tables", "same", 2),  # and leaves the unsure tables apart
    ("figures", "logo", 0), ("figures", "none", 0),  # it has no answer of its own for an unsure picture
])  # fmt: skip
def test_the_local_model_decides_unless_it_contradicts_the_logistic_regression(trained, step, label, frontier_asked):
    vlm, frontier = confirming((label, 0.9)), FakeTier(TierError("no answer"), name="frontier")
    ask(replace(trained, **{step: getattr(all_unsure(trained), step)}), vlm, frontier)
    kind = {"figures": Question, "captions": CaptionQuestion, "tables": TableQuestion}[step]  # other steps can have a question too
    asked = [sum(isinstance(q, kind) for q in tier.questions) for tier in (vlm, frontier)]
    assert asked[0] > 0 and asked[1] == frontier_asked


def test_a_local_model_alone_that_disagrees_changes_nothing(unsure_captions, unsure_tables):
    for models, label in ((unsure_captions, "none"), (unsure_tables, "same")):
        out, summary = ask(models, confirming((label, 1.0)))
        assert out == clean(report(), models)[0] and summary["solved_vlm"] == 0 < summary["asked_vlm"]


def test_only_the_local_model_just_confirms():
    assert VlmTier.only_confirms is True and FrontierTier.only_confirms is False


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
    assert lines[3].startswith('1. "Figure 1: \\"Map\\" Answer 2", page 3, left 0.25') and ", bottom 0.58, probability 0." in lines[3]
    assert lines[4].startswith("2. \"Figure 2: A drawing that Docling didn't find\", page 3, left ") and ", probability 0." in lines[4]
    assert prompt.labels == ("1", "2", "none") and prompt.schema["properties"]["label"]["enum"] == ["1", "2", "none"]


def text(doc: dict, page: int, box: tuple, content: str, label: str = "text") -> str:
    """Adds a text block and returns its ref."""
    ref, (left, top, right, bottom) = f"#/texts/{len(doc['texts'])}", box
    prov = {"page_no": page, "bbox": {"l": left, "t": top, "r": right, "b": bottom, "coord_origin": "BOTTOMLEFT"}, "charspan": [0, 1]}
    doc["texts"].append({"self_ref": ref, "parent": {"$ref": "#/body"}, "children": [], "label": label, "text": content, "orig": content, "prov": [prov]})
    doc["body"]["children"].append({"$ref": ref})
    return ref


def offered(doc: dict, blocks: list) -> list[tuple[str, float | None]]:
    question = make_caption_question(CaptionIndex(doc), doc["pictures"][6], blocks)
    return [] if question is None else [(c.refs[0], c.p) for c in question.candidates]


def test_text_that_the_logistic_regression_skips_is_offered_too():
    """Plain text close to the picture, and figure captions on the pages before and after. Without a probability."""
    doc = report()
    near = text(doc, 3, (150, 320, 450, 310), "A panel title in plain text")
    text(doc, 3, (150, 60, 450, 50), "Body text far from the picture")
    before, after = text(doc, 2, (150, 90, 450, 80), "Figure 0: On the page before"), text(doc, 4, (150, 700, 450, 690), "Figure 3: On the page after")
    text(doc, 4, (150, 600, 450, 590), "Body text on the page after")
    text(doc, 5, (150, 600, 450, 590), "Figure 4: Two pages later")
    assert offered(doc, [(0.4, ["#/texts/0"]), (0.1, ["#/texts/3"])]) == [("#/texts/0", 0.4), ("#/texts/3", 0.1), (near, None), (before, None), (after, None)]


def test_running_headers_and_table_captions_are_not_offered():
    doc = report()
    for page in (2, 3, 4):
        text(doc, page, (150, 320, 450, 310), "Technical report 2024")
    text(doc, 3, (150, 320, 450, 310), "Page 3", "page_footer")
    text(doc, 3, (150, 320, 450, 310), "Table 9: Something else")
    assert offered(doc, [(0.4, ["#/texts/0", "#/texts/3"])]) == [("#/texts/0", 0.4)]


def test_nothing_to_choose_from_is_no_question():
    doc = report()
    doc["texts"] = []
    assert offered(doc, []) == []


def test_the_number_of_blocks_is_limited():
    doc = report()
    for i in range(9):
        text(doc, 3, (150, 325 - i, 450, 315 - i), f"Near {i}")
        for page in (2, 4):
            text(doc, page, (150, 300 - i, 450, 290 - i), f"Figure {page}{i}: Other page")
    found = offered(doc, [(0.4 - i / 100, ["#/texts/0"]) for i in range(9)])
    assert len(found) == MAX_CANDIDATES == 12 and [p is not None for _, p in found] == [True] * 5 + [False] * 7


def test_an_offered_block_becomes_the_caption(unsure_captions):
    """Also one from another page that only the vision model considered. The document tree stays correct (see ask)."""
    doc = report()
    ref = text(doc, 4, (150, 700, 450, 690), "Figure 3: On the page after")
    out, _ = ask(unsure_captions, FakeTier(lambda q: (str([c.refs for c in q.candidates].index((ref,)) + 1), 0.9)), doc=doc)
    assert captions(out) == [{"$ref": ref}]


def test_the_places_of_the_other_figures_are_shown():
    doc = report()
    q = make_caption_question(CaptionIndex(doc), doc["pictures"][6], [(0.4, ["#/texts/0"])])
    assert [page for page, _ in q.others] == [3] and make_prompt(q).text.count("Another figure: page 3, left ") == 1


@pytest.mark.parametrize(
    "p, decision, asked",
    [(CAPTION_FROM - 0.01, "none", False), (CAPTION_FROM, "none", True), (CAPTION_BELOW - 0.01, "caption", True), (CAPTION_BELOW, "caption", False),
     (0.99, "pass_on", True), (0.01, "pass_on", True)],
)  # fmt: skip
def test_where_captions_are_asked(p, decision, asked):
    """An unsure case (pass_on) is always asked, whatever the thresholds of the model are."""
    doc, vlm = report(), FakeTier(("none", 0.9))
    answer = Cascade([vlm]).start().captions(doc)(doc["pictures"][6], decision, [(p, ["#/texts/0"])])
    assert (len(vlm.questions) == 1, answer) == (asked, [] if asked else None)


def test_a_picture_without_any_block_is_not_asked():
    doc, vlm = report(), FakeTier(("1", 1))
    assert Cascade([vlm]).start().captions(doc)(doc["pictures"][6], "none", []) is None and vlm.questions == []


def test_a_caption_of_two_blocks_is_one_candidate_with_the_box_around_both():
    doc = report()
    [c] = make_caption_question(CaptionIndex(doc), doc["pictures"][6], [(0.4, ["#/texts/0", "#/texts/3"])]).candidates
    assert c.text == "Figure 1: Property map Figure 2: A drawing that Docling didn't find"
    assert c.box == pytest.approx((150 / 612, 452 / 792, 450 / 612, 692 / 792))


# ---------- tables ----------


def test_a_table_answer_decides(unsure_tables):
    vlm = FakeTier(lambda q: ("same", 0.9) if q.second.page == 5 else ("different", 0.9))
    out, summary = ask(unsure_tables, vlm, doc=linked_report())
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
    ask(unsure_tables, vlm, doc=linked_report())
    first, second = vlm.questions
    assert first.image is None and first.guess_p > 0.5  # the made-up tables do belong together
    text = make_prompt(first).text.split("\n")
    assert text[1].startswith("First table: page 4, 3 columns, left 0.10") and text[2] == 'Title: "Table 1: Drill holes"'
    assert text[3:6] == ['Header row: "Hole | From | To"', 'Last rows: "DH-1 | 0 | 5"', 'Last rows: "DH-2 | 5 | 9"']
    assert text[6].startswith("Second table: page 5, 3 columns") and text[-2:] == ['First rows: "DH-3 | 9 | 12"', "Text between them: none"]
    assert second.second.title == "Table 2: Assays" and make_prompt(second).labels == ("same", "different")


@pytest.mark.parametrize(
    "p, decision, asked",
    [(TABLE_FROM - 0.01, "separate", False), (TABLE_FROM, "separate", True), (TABLE_BELOW - 0.01, "merge", True), (TABLE_BELOW, "merge", False), (0.95, "pass_on", True)],
)  # fmt: skip
def test_where_tables_are_asked(trained, p, decision, asked):
    doc, vlm = report(), FakeTier(("different", 0.9))
    pair = predict(trained.tables, doc_rows("", doc, {"#/tables/0", "#/tables/1"}))[0]
    answer = Cascade([vlm]).start().tables(doc)({**pair, "p_merge": p, "decision": decision})
    assert (len(vlm.questions) == 1, answer) == (asked, False if asked else None)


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


@pytest.mark.parametrize("label", ["0", str(MAX_CANDIDATES + 1), "yes", ""])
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
    ask(unsure_tables, FrontierTier(Settings(frontier_enabled=True, anthropic_api_key="made-up")), doc=linked_report())
    [content] = [m["content"] for m in sent[0]["messages"]]
    assert [block["type"] for block in content] == ["text"] and "DH-3" in content[0]["text"]
    assert sent[0]["output_config"]["format"]["schema"]["properties"]["label"]["enum"] == ["same", "different"]
    assert "minimum" not in json.dumps(sent[0]["output_config"])
