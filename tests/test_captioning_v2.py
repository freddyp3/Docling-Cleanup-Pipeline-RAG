"""Caption correction v2: pair features, model, decision, comparison helpers and CLI, on hand-made documents."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.benchmark.captions import GtCaption
from src.captioning import compare
from src.captioning.__main__ import run_v2
from src.captioning.assign import tree_problems
from src.captioning.model import Model, best_blocks, correct, decide, fit, holds_part, load_rows, matrix
from src.captioning.pairs import FEATURES, TESTED, candidates, doc_rows, pictures_in_play
from tests.test_captioning import caps, make_doc

PIC = (100, 600, 500, 300)  # l, t, r, b


def row(rows, picture, ref):
    return next(r for r in rows if r["picture"] == f"#/pictures/{picture}" and r["refs"] == f"#/texts/{ref}")


def model(**weights):
    """A hand-set model: score = intercept + sum of weight x feature."""
    w = {"distance": -1.0, "nearest_block": 2.0, "nearest_picture": 2.0, "usual_side": 2.0, "docling_link": 1.0, **weights}
    n = len(FEATURES)
    return Model(list(FEATURES), [0.0] * n, [1.0] * n, [w[f] for f in FEATURES], w.get("intercept", 0.0))


# ---------- pairs and features ----------


def test_features_of_one_pair():
    doc = make_doc(pictures=[(1, PIC, [0])], texts=[(1, (150, 290, 450, 280), "caption", "Figure 1: Map")])
    r = doc_rows("d", doc)[0]
    assert {k: r[k] for k in ("doc", "page", "picture", "refs")} == {"doc": "d", "page": 1, "picture": "#/pictures/0", "refs": "#/texts/0"}
    assert r["distance"] == pytest.approx(math.log1p(10))
    assert (r["nearest_block"], r["nearest_picture"], r["usual_side"], r["docling_link"]) == (1, 1, 0.0, 1)
    assert set(FEATURES) | set(TESTED) <= set(r)


def test_nearest_with_two_stacked_figures():
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 500), []), (1, (100, 470, 500, 250), [])],
        texts=[(1, (150, 495, 450, 485), "caption", "Figure 1: Top"), (1, (150, 242, 450, 232), "caption", "Figure 2: Bottom")],
    )
    rows = doc_rows("d", doc)
    assert (row(rows, 0, 0)["nearest_block"], row(rows, 0, 0)["nearest_picture"]) == (1, 1)
    assert (row(rows, 1, 0)["nearest_block"], row(rows, 1, 0)["nearest_picture"]) == (0, 0)  # 15 pt above, but 8 pt below is nearer
    assert (row(rows, 1, 1)["nearest_block"], row(rows, 1, 1)["nearest_picture"]) == (1, 1)
    assert row(rows, 0, 1)["picture_between"] == 1 and row(rows, 0, 1)["text_between"] == 1


def test_no_distance_limit_but_must_be_above_or_below():
    doc = make_doc(
        pictures=[(1, PIC, [])],
        texts=[(1, (150, 60, 450, 50), "caption", "Figure 1: Far below"), (1, (510, 450, 600, 440), "caption", "Figure 2: Beside")],
    )
    assert [r["refs"] for r in doc_rows("d", doc)] == ["#/texts/0"]


def test_usual_side_comes_from_the_other_captions():
    below = [(p, (150, 290, 450, 280), "caption", f"Figure {p}: Map") for p in (1, 2, 3)]
    doc = make_doc(
        pictures=[(p, PIC, []) for p in (1, 2, 3, 4)],
        texts=[*below, (4, (150, 620, 450, 610), "caption", "Figure 4: Above"), (4, (150, 290, 450, 280), "caption", "Core photo")],
        pages=(1, 2, 3, 4),
    )
    rows = doc_rows("d", doc)
    assert row(rows, 0, 0)["usual_side"] == pytest.approx((2 * 2 - 3) / 4)  # the two other "below" captions against one "above"
    assert row(rows, 3, 3)["usual_side"] == pytest.approx(-3 / 4)  # three captions, none on this side
    assert row(rows, 3, 4)["usual_side"] == 0.0  # doesn't start with "Figure N"


def test_running_header_pictures_are_out_of_play():
    logo, map_ = (40, 780, 120, 760), PIC
    doc = make_doc(
        pictures=[*((p, logo, []) for p in (1, 2, 3)), *((p, map_, []) for p in (1, 2, 3))],
        texts=[(1, (60, 750, 300, 740), "caption", "Figure 1: Right under the logo")],
        pages=(1, 2, 3),
    )
    assert [p.ref for p in pictures_in_play(doc)] == ["#/pictures/3", "#/pictures/4", "#/pictures/5"]  # same place, but not at the edge
    rows = doc_rows("d", doc)
    assert [r["picture"] for r in rows] == ["#/pictures/3"] and rows[0]["nearest_picture"] == 1


def test_candidates():
    doc = make_doc(
        pictures=[(1, PIC, [])],
        texts=[
            (1, (100, 290, 300, 280), "list_item", "(a) View of the camp"),
            (1, (100, 270, 300, 260), "caption", "Table 3: Assays"),
            (1, (100, 250, 300, 240), "section_header", "14.6 Compositing"),
            (1, (100, 230, 300, 220), "caption", "Summary of drill holes"),
            (1, (100, 210, 300, 200), "text", "The camp is shown in the photo."),
            (1, (100, 320, 300, 310), "section_header", "Copper"),
        ],
        tables=[(1, (100, 190, 500, 100), [3])],
    )
    assert [u.refs for u in candidates(doc)] == [["#/texts/5"], ["#/texts/0"]]


def test_picture_of_a_table_keeps_the_table_caption_docling_gave_it():
    def doc(linked, in_table=False):
        d = make_doc(
            pictures=[(1, (100, 700, 500, 560), [0] if linked else []), (1, (100, 530, 500, 400), [])],
            texts=[(1, (100, 550, 400, 540), "caption", "Table 3: Climate data")],
            tables=[(1, (100, 300, 500, 200), [])],
        )
        if in_table:
            d["tables"][0]["captions"] = [{"$ref": "#/texts/0"}]
        return d

    assert caps(correct(doc(linked=True), model())[0]) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": []}  # not the one below
    assert caps(correct(doc(linked=False), model())[0]) == {"#/pictures/0": [], "#/pictures/1": []}
    assert caps(correct(doc(linked=True, in_table=True), model())[0]) == {"#/pictures/0": [], "#/pictures/1": []}


# ---------- model ----------


def training_rows(n=60):
    rng = np.random.default_rng(0)
    rows = [{f: float(x) for f, x in zip(FEATURES, rng.normal(size=len(FEATURES)))} for _ in range(n)]
    for r in rows:
        r["label"] = int(r["nearest_block"] + 0.5 * r["usual_side"] + 0.2 * r["distance"] > 0)
    return rows


def test_saved_model_gives_scikit_learns_probabilities(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rows = training_rows()
    m = fit(rows, training_docs=["b", "a"])
    x, y = matrix(rows, list(FEATURES)), [r["label"] for r in rows]
    scaler = StandardScaler().fit(x)
    expected = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(x), y).predict_proba(scaler.transform(x))[:, 1]
    loaded = Model.load(m.save(tmp_path / "m.json"))
    assert loaded == m and loaded.training_docs == ["a", "b"]
    np.testing.assert_allclose(loaded.proba(rows), expected, atol=1e-9)
    score = {f: w for f, w in loaded.weights().items()}
    up = [{**rows[0], "usual_side": rows[0]["usual_side"] + 1}]
    logit = lambda p: math.log(p / (1 - p))
    assert logit(loaded.proba(up)[0]) - logit(loaded.proba(rows[:1])[0]) == pytest.approx(score["usual_side"])


def test_best_blocks_takes_the_most_likely_and_the_first_on_a_tie():
    rows = [{"picture": "p", "refs": "a"}, {"picture": "p", "refs": "b"}, {"picture": "p", "refs": "c"}, {"picture": "q", "refs": "a"}]
    best = best_blocks(rows, np.array([0.2, 0.9, 0.9, 0.1]))
    assert {k: (p, r["refs"]) for k, (p, r) in best.items()} == {"p": (0.9, "b"), "q": (0.1, "a")}


# ---------- decision and output ----------


def pairs(*items):
    """(picture, block, probability, "Figure N" or not), all on one page"""
    return [{"page": 1, "picture": p, "refs": b, "figure_n": int(n)} for p, b, _, n in items], np.array([x[2] for x in items])


def chosen(*items, **kw):
    return {pic: r["refs"] for pic, (_, r) in decide(*pairs(*items), **kw).items()}


def test_two_figures_dont_share_a_caption_while_another_is_left_over():
    """The upper caption is a bit closer to the lower photo than its own."""
    page = [("top", "7", 0.7, 1), ("top", "8", 0.01, 1), ("low", "7", 0.7, 1), ("low", "8", 0.4, 1)]
    assert chosen(*page) == {"top": "7", "low": "8"}
    assert chosen(*page, bonus=0) == {"top": "7", "low": "7"}
    assert chosen(*reversed(page)) == {"top": "7", "low": "8"}


def test_a_row_of_photos_shares_the_only_caption():
    assert chosen(("a", "1", 0.9, 1), ("b", "1", 0.6, 1), ("c", "1", 0.1, 1)) == {"a": "1", "b": "1"}
    # a second caption that fits none of them changes nothing
    assert chosen(("a", "1", 0.9, 1), ("b", "1", 0.6, 1), ("a", "2", 0.001, 1), ("b", "2", 0.001, 1)) == {"a": "1", "b": "1"}


def test_the_title_of_a_group_does_not_replace_a_charts_own_line():
    page = [("a", "copper", 0.7, 0), ("a", "fig", 0.4, 1), ("b", "zinc", 0.7, 0), ("b", "fig", 0.4, 1)]
    assert chosen(*page) == {"a": "copper", "b": "zinc"}


def test_pages_are_decided_apart_and_the_cutoff_holds():
    rows, probs = pairs(("a", "1", 0.9, 1), ("b", "2", 0.19, 0))
    rows[1]["page"] = 2
    assert list(decide(rows, probs)) == ["a"] and decide([], np.zeros(0)) == {}


def test_the_second_opinion_gets_the_chosen_block_first():
    """Not the most likely one: the cascade takes the first as the guess."""
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 500), []), (1, (100, 480, 500, 250), [])],
        texts=[(1, (150, 493, 450, 486), "caption", "Photo 1: Top"), (1, (150, 235, 450, 225), "caption", "Photo 2: Bottom")],
    )
    seen = {}
    out, _ = correct(doc, model(usual_side=0.0, docling_link=0.0), second_opinion=lambda pic, decision, blocks: seen.update({pic["self_ref"]: blocks}))
    assert caps(out) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/1"]}
    low = seen["#/pictures/1"]
    assert low[0][1] == ["#/texts/1"] and low[0][0] < low[1][0]


def two_photos(**kw):
    return make_doc(
        pictures=[(1, (100, 600, 290, 300), kw.get("linked", [])), (1, (310, 600, 500, 300), [])],
        texts=[(1, (150, 290, 450, 280), "caption", "Figure 1: Two photos"), (1, (100, 100, 500, 60), "text", "Body text.")],
    )


def test_one_caption_for_two_photos_and_the_document_stays_consistent():
    doc = two_photos()
    before = copy.deepcopy(doc)
    out, preds = correct(doc, model(), "d")
    assert doc == before
    assert caps(out) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/0"]}
    assert tree_problems(out) == []
    assert out["texts"][0]["parent"] == {"$ref": "#/pictures/0"}
    assert [(t["self_ref"], t["text"]) for t in out["texts"]] == [(t["self_ref"], t["text"]) for t in doc["texts"]]
    assert [(p["decision"], p["refs"], p["text"]) for p in preds] == [("caption", "#/texts/0", "Figure 1: Two photos")] * 2
    assert json.dumps(correct(doc, model(), "d")[0]) == json.dumps(out)


@pytest.mark.parametrize("intercept, decision, linked", [(0.0, "caption", True), (-2.0, "pass_on", True), (-4.0, "none", False)])
def test_cutoff_and_pass_on(intercept, decision, linked):
    out, preds = correct(two_photos(), model(intercept=intercept))  # score = intercept + 4 - log(11) = intercept + 1.6
    assert {p["decision"] for p in preds} == {decision}
    assert [bool(v) for v in caps(out).values()] == [linked] * 2


def test_wrong_input_link_is_removed():
    doc = make_doc(pictures=[(1, PIC, [0])], texts=[(1, (100, 100, 500, 60), "text", "Body text linked by mistake.")])
    doc["body"]["children"] = [{"$ref": "#/pictures/0"}]
    out, preds = correct(doc, model())
    assert caps(out) == {"#/pictures/0": []} and preds[0]["decision"] == "none"
    assert tree_problems(out) == [] and out["body"]["children"] == [{"$ref": "#/pictures/0"}, {"$ref": "#/texts/0"}]


def test_furniture_gets_no_caption_and_takes_none():
    doc = make_doc(
        pictures=[(1, (100, 260, 500, 200), [0]), (1, PIC, [])],  # the furniture picture is closer to the caption
        texts=[(1, (150, 275, 450, 265), "caption", "Figure 1: Map")],
    )
    doc["pictures"][0]["content_layer"] = "furniture"
    out, preds = correct(doc, model())
    assert caps(out) == {"#/pictures/0": [], "#/pictures/1": ["#/texts/0"]}
    assert [p["decision"] for p in preds] == ["not_a_figure", "caption"]
    assert tree_problems(out) == []


@pytest.mark.parametrize("doc", [make_doc([], []), make_doc([(1, PIC, [])], []), make_doc([], [(1, (1, 9, 9, 1), "caption", "Figure 1")])])
def test_documents_without_pictures_or_texts_are_unchanged(doc):
    out, preds = correct(doc, model())
    assert out == doc and [p["decision"] for p in preds] == ["none"] * len(doc["pictures"])


# ---------- the final model on the behaviour list ----------


@pytest.fixture(scope="module")
def final():
    """The saved model, the one the test split is run with."""
    return Model.load(Path(__file__).resolve().parents[1] / "models" / "caption_v2.json")


def without_links(doc):
    """The document without the only things v2 may change."""
    doc = copy.deepcopy(doc)
    for item in [doc["body"], *doc["texts"], *doc["pictures"]]:
        for key in ("captions", "children", "parent"):
            item.pop(key, None)
    return doc


def test_own_caption_before_the_group_caption(final):
    """"(a)" and "(b)" win over the caption of the whole row; the photo without its own gets that one."""
    doc = make_doc(
        pictures=[(1, (80, 600, 220, 450), []), (1, (230, 600, 370, 450), []), (1, (380, 600, 520, 450), [])],
        texts=[(1, (90, 445, 210, 433), "text", "(a) North wall"), (1, (240, 445, 360, 433), "list_item", "(b) South wall"),
               (1, (80, 425, 520, 413), "caption", "Figure 1: Pit walls")],
    )
    assert list(caps(correct(doc, final)[0]).values()) == [["#/texts/0"], ["#/texts/1"], ["#/texts/2"]]


def test_running_header_is_no_caption_even_if_docling_linked_it(final):
    pages = (1, 2, 3, 4)
    doc = make_doc(
        pictures=[(p, PIC, [i]) for i, p in enumerate(pages)],
        texts=[(p, (100, 620, 500, 610), "caption", f"Page {p} of 99") for p in pages]
        + [(p, (100, 640, 500, 630), "page_header", "Technical Report") for p in pages],
        pages=pages,
    )
    out, _ = correct(doc, final)
    assert not any(caps(out).values()) and tree_problems(out) == []


def test_running_header_that_starts_like_a_figure(final):
    """"Exhibit 99.1" at the top of every page is a header, not a caption."""
    pages = (1, 2, 3)
    doc = make_doc(
        pictures=[(p, PIC, []) for p in pages],
        texts=[(p, (100, 620, 500, 610), "page_header", "Exhibit 99.1") for p in pages]
        + [(p, (150, 290, 450, 280), "caption", f"Figure {p}: Map") for p in pages],
        pages=pages,
    )
    assert list(caps(correct(doc, final)[0]).values()) == [["#/texts/3"], ["#/texts/4"], ["#/texts/5"]]


def test_only_links_change(final):
    """Docling swapped two captions; a table keeps its own."""
    doc = make_doc(
        pictures=[(1, (100, 700, 500, 540), [1]), (1, (100, 500, 500, 340), [0])],
        texts=[(1, (150, 530, 450, 520), "caption", "Figure 1: Top"), (1, (150, 330, 450, 320), "caption", "Figure 2: Bottom"),
               (1, (150, 300, 450, 290), "caption", "Table 1: Assays")],
        tables=[(1, (100, 280, 500, 100), [2])],
    )
    out, _ = correct(doc, final)
    assert caps(out) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": ["#/texts/1"]}
    assert without_links(out) == without_links(doc) and out["tables"] == doc["tables"] and tree_problems(out) == []


def test_missing_and_empty_boxes(final):
    """Without a box, or with a box of no width, there is no pair. The normal picture still gets its caption."""
    doc = make_doc(
        pictures=[(1, PIC, []), (1, PIC, [1]), (1, (300, 600, 300, 300), [])],
        texts=[(1, (150, 290, 450, 280), "caption", "Figure 1: Map"), (1, PIC, "caption", "Figure 2: No box"),
               (1, (200, 290, 200, 280), "caption", "Figure 3: No width")],
    )
    doc["pictures"][1]["prov"], doc["texts"][1]["prov"] = [], []
    out, preds = correct(doc, final)
    assert caps(out) == {"#/pictures/0": ["#/texts/0"], "#/pictures/1": [], "#/pictures/2": []}
    assert preds[1]["page"] == "" and tree_problems(out) == []


# ---------- comparison ----------


def test_most_likely_shares_a_block_and_one_to_one_does_not():
    rows = {"d": [{"picture": p, "refs": r} for p, r in (("p", "a"), ("q", "a"), ("q", "b"))]}
    probs = {"d": np.array([0.9, 0.8, 0.3])}
    assert compare.most_likely(rows, probs) == {("d", "p"): ["a"], ("d", "q"): ["a"]}
    assert compare.one_to_one(rows, probs) == {("d", "p"): ["a"], ("d", "q"): ["b"]}


def test_held_out_company_is_never_trained_on():
    rows = {d: [{"doc": d}] for d in ("1_a", "1_b", "2_a", "3_a")}
    seen = []

    def fake(train, features):
        docs = {r["doc"] for r in train}
        return lambda rs: seen.append((docs, {r["doc"] for r in rs})) or np.zeros(len(rs))

    assert set(compare.out_of_fold(rows, {}, fake, [])) == set(rows)
    assert all({d.split("_")[0] for d in train}.isdisjoint(d.split("_")[0] for d in held) for train, held in seen)


def test_outcomes_and_causes():
    truth = {"d": {"p": GtCaption(["t1"]), "q": GtCaption([], "typed caption"), "r": GtCaption([])}}
    assert compare.outcomes(truth, {("d", "p"): ["t1"], ("d", "q"): ["t1"], ("d", "r"): ["t1"]}) == {
        ("d", "p"): "correct", ("d", "q"): "wrong", ("d", "r"): "extra"}
    texts = {"t1": (1, "Figure 1: Map"), "t2": (2, "Figure 2: Map"), "t3": (1, "Table 1: Assays"), "t4": (1, "(a) Camp")}
    assert compare.cause(GtCaption([], "typed"), [], texts, 1, False, None) == "Docling never read the caption"
    assert compare.cause(GtCaption(["t2"]), [], texts, 1, False, None) == "caption is on another page"
    assert compare.cause(GtCaption(["t3"]), [], texts, 1, False, None) == "true caption is not a candidate"
    assert compare.cause(GtCaption(["t4"]), ["t1"], texts, 1, True, "#/pictures/9") == "took another picture's caption"
    assert compare.cause(GtCaption(["t1"]), [], texts, 1, True, None) == "probability below the cutoff"


@pytest.mark.parametrize("block, typed, unclear", [
    ("Figure 1-1: Output of the first", "Figure 1-1: Output of the first site per year", True),  # cut off
    ("Figure 1: North Figure 2: South", "Figure 2: South", True),  # two captions in one block
    ("rigure 2 Map of the sites", "Figure 2 Map of the sites, 2001", True),  # a reading error
    ("Figure 3: Photos of the visit", "The main gate", False), ("", "Map", False),
])  # fmt: skip
def test_a_block_that_holds_a_part_of_a_typed_caption(block, typed, unclear):
    assert holds_part(block, typed) is unclear


def test_unclear_pairs_are_not_learned_from():
    rows = training_rows()
    noise = [{**r, "label": 1 - r["label"], "unclear": 1} for r in rows[:20]]
    assert fit(rows + noise) == fit(rows) != fit(rows + [{**r, "unclear": 0} for r in noise])


# ---------- files ----------


@pytest.fixture
def data(tmp_path):
    """Three small dev reports (captions below, with a heading above as a decoy) and one test report without ground truth."""
    for stage in ("01_raw_docling", "02_post_processed", "03_manual_refined/annotations"):
        (tmp_path / stage).mkdir(parents=True)
    for name in ("1_a", "2_a", "3_a", "4_t"):
        pages = (1, 2, 3)
        doc = make_doc(
            pictures=[(p, PIC, []) for p in pages],
            texts=[(p, (150, 290, 450, 280), "caption", f"Figure {p}: Map") for p in pages]
            + [(p, (150, 635, 450, 625), "caption", "Results of the program") for p in pages[:2]],
            pages=pages,
        )
        doc["texts"][0]["text"] += name  # not the same report under four companies
        (tmp_path / "01_raw_docling" / f"{name}.json").write_text(json.dumps(doc))
        if name != "4_t":
            (tmp_path / "02_post_processed" / f"{name}.json").write_text(json.dumps(doc))
            truth = {f"#/pictures/{i}": {"furniture": "none", "fixed": True, "captions": [f"#/texts/{i}"]} for i in range(3)}
            (tmp_path / "03_manual_refined" / "annotations" / f"{name}.json").write_text(json.dumps({"pictures": truth}))
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["1_a", "2_a", "3_a"], "test": ["4_t"]}))
    return tmp_path


def test_run_writes_documents_predictions_and_the_model(data):
    rows, truth, _ = load_rows(data, ["1_a"])
    assert sum(r["label"] for r in rows["1_a"]) == 3 and truth["1_a"]["#/pictures/0"].refs == ["#/texts/0"]
    for split, docs in (("dev", ["1_a", "2_a", "3_a"]), ("test", ["4_t"])):  # test: no ground truth file, so none is read
        run_v2(data, split, "01_raw_docling", "out", data / "splits.json", data / "m.json", log=lambda *a: None)
        for d in docs:
            assert caps(json.loads((data / "out" / f"{d}.json").read_text())) == {f"#/pictures/{i}": [f"#/texts/{i}"] for i in range(3)}
    lines = (data / "out" / "caption_v2_predictions.csv").read_text().splitlines()
    assert len(lines) == 1 + 4 * 3 and lines[0].startswith("doc,page,picture,decision,probability,refs")
    assert Model.load(data / "m.json").training_docs == ["1_a", "2_a", "3_a"]


def test_a_typed_caption_makes_its_cut_off_block_unclear(data):
    path = data / "03_manual_refined" / "annotations" / "1_a.json"
    truth = json.loads(path.read_text())
    truth["pictures"]["#/pictures/0"] |= {"captions": [], "caption_text": "Figure 1: Map1_a of the north"}
    path.write_text(json.dumps(truth))
    rows, _, _ = load_rows(data, ["1_a"])
    assert {r["refs"]: (r["label"], r["unclear"]) for r in rows["1_a"] if r["picture"] == "#/pictures/0"} == {
        "#/texts/0": (0, 1), "#/texts/3": (0, 0),
    }  # fmt: skip
    assert sum(r["unclear"] for r in rows["1_a"]) == 1


def test_a_reports_own_labels_never_reach_its_prediction(data):
    """Dev run, then again with a false label in report 1_a: the final model changes, the prediction for 1_a doesn't."""
    def run():
        run_v2(data, "dev", "01_raw_docling", "out", data / "splits.json", data / "m.json", log=lambda *a: None)
        lines = (data / "out" / "caption_v2_predictions.csv").read_text().splitlines()
        return [line for line in lines if line.startswith("1_a,")], (data / "m.json").read_text()

    before, model_before = run()
    labels = data / "03_manual_refined" / "annotations" / "1_a.json"
    labels.write_text(labels.read_text().replace("#/texts/0", "#/texts/3"))  # the heading above instead of the caption
    after, model_after = run()
    assert len(before) == 3 and after == before and model_after != model_before


def test_compare_writes_its_tables(data, tmp_path):
    compare.run(data, ["1_a", "2_a", "3_a"], tmp_path / "res", log=lambda *a: None)
    names = {p.name for p in (tmp_path / "res").iterdir()}
    assert {"comparison_dev.csv", "features_dev.csv", "cutoffs_dev.csv", "v1_max_gap_dev.csv", "companies_dev.csv"} <= names
