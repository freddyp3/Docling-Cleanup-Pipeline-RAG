import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.benchmark.figures import load_predictions
from src.filtering import apply
from src.filtering.model import (
    CATEGORIES,
    MODEL_FEATURES,
    THRESHOLDS,
    CategoryModel,
    Model,
    company,
    content_hash,
    cv_folds,
    cv_groups,
    decide,
    fit,
)
from tests.test_filtering_features import H, W, picture, png_uri, text

MIN = {c: 0.5 for c in CATEGORIES}
MARGIN = {c: 0.2 for c in CATEGORIES}


# ---------- decision rule ----------


@pytest.mark.parametrize(
    "p, expected",
    [
        ({"header_footer": 0.9, "logo": 0.6, "other": 0.0, "decorative": 0.0}, ("remove", "header_footer")),
        ({"header_footer": 0.5, "logo": 0.3, "other": 0.0, "decorative": 0.0}, ("remove", "header_footer")),  # both edges
        ({"header_footer": 0.4, "logo": 0.1, "other": 0.0, "decorative": 0.0}, ("keep", "header_footer")),  # under min_conf
        ({"header_footer": 0.9, "logo": 0.8, "other": 0.0, "decorative": 0.0}, ("remove", "header_footer")),  # both confident
        ({"header_footer": 0.6, "logo": 0.45, "other": 0.0, "decorative": 0.0}, ("pass_on", "header_footer")),  # close, runner-up unsure
        ({"header_footer": 0.0, "logo": 0.0, "other": 0.55, "decorative": 0.5}, ("remove", "other")),  # runner-up at min_conf
        ({"header_footer": 0.0, "logo": 0.0, "other": 0.55, "decorative": 0.49}, ("pass_on", "other")),
    ],
)
def test_decide(p, expected):
    rule, top, p_top = decide(p, MIN, MARGIN, 0.5)
    assert (rule, top) == expected and p_top == max(p.values())


def test_keep_below_between_min_conf_and_it_is_pass_on():
    p = {"header_footer": 0.6, "logo": 0.0, "other": 0.0, "decorative": 0.0}
    assert decide(p, {**MIN, "header_footer": 0.7}, MARGIN, 0.5)[0] == "pass_on"
    assert decide(p, {**MIN, "header_footer": 0.7}, MARGIN, 0.65)[0] == "keep"


# ---------- model ----------


def test_model_json_round_trip_matches_sklearn(tmp_path: Path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    feats = MODEL_FEATURES["header_footer"]
    rows = [{f: float(rng.random()) for f in feats} for _ in range(60)]
    labels = ["header_footer" if r["repeat_box_share"] > 0.5 else "none" for r in rows]
    labels[0] = "logo"
    m = fit({"d": [{**r, "ref": str(i)} for i, r in enumerate(rows)]}, {"d": {str(i): lab for i, lab in enumerate(labels)}}, [])
    loaded = Model.load(m.save(tmp_path / "m.json"))
    assert json.loads((tmp_path / "m.json").read_text())["training_docs"] == ["d"]
    x = np.array([[r[f] for f in feats] for r in rows])
    s = StandardScaler().fit(x)
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(s.transform(x), [lab == "header_footer" for lab in labels])
    assert loaded.proba(rows)["header_footer"] == pytest.approx(lr.predict_proba(s.transform(x))[:, 1])
    assert (loaded.min_conf, loaded.margin, loaded.keep_below) == (THRESHOLDS["min_conf"], THRESHOLDS["margin"], THRESHOLDS["keep_below"])
    assert json.loads((tmp_path / "m.json").read_text())["thresholds"] == THRESHOLDS


def test_cv_groups_merge_companies_with_identical_documents():
    docs = ["001_A_x", "002_B_x", "003_C_x", "003_C_y", "004_D_x"]
    content = {"001_A_x": "h1", "002_B_x": "h2", "003_C_x": "h1", "003_C_y": "h3", "004_D_x": "h2"}
    groups = cv_groups(docs, content)
    assert groups == {"001+003": ["001_A_x", "003_C_x", "003_C_y"], "002+004": ["002_B_x", "004_D_x"]}
    for train_docs, held in cv_folds(docs, content):
        assert {content[d] for d in held}.isdisjoint(content[d] for d in train_docs)
        assert {company(d) for d in held}.isdisjoint(company(d) for d in train_docs)
    assert len(cv_groups(docs)) == 4  # no content: one group per company


def test_content_hash_is_the_text_of_the_text_items():
    a, b = doc_json("same"), doc_json("same")
    b["pictures"] = []
    assert content_hash(a) == content_hash(b) != content_hash(doc_json("other"))


def test_cv_folds_never_put_a_company_on_both_sides():
    docs = ["001_A_x", "001_A_y", "002_B_x", "003_C_x", "003_C_y"]
    folds = cv_folds(docs)
    assert len(folds) == 3
    held_all = []
    for train_docs, held in folds:
        assert {company(d) for d in held}.isdisjoint(company(d) for d in train_docs)
        assert len({company(d) for d in held}) == 1 and sorted(train_docs + held) == sorted(docs)
        held_all += held
    assert sorted(held_all) == sorted(docs)


# ---------- output (figures) ----------


def doc_json(caption: str = "t") -> dict:
    """2 pages. Page 1: a header picture and a captioned figure; page 2: a picture. caption: the caption's text."""
    uri = png_uri(0.3)
    pictures = [
        picture(0, 1, (30, 20, 130, 60), uri),
        picture(1, 1, (100, 300, 500, 600), uri, ["#/texts/0"]),
        picture(2, 2, (100, 300, 500, 600), uri),
    ]
    for p in pictures:
        p.update({"content_layer": "body", "annotations": []})
    texts = [text(0, 1, (100, 610, 500, 630), "caption")]
    texts[0]["content_layer"] = "body"
    texts[0]["text"] = caption
    pages = {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in (1, 2)}
    return {"schema_name": "DoclingDocument", "pictures": pictures, "texts": texts, "pages": pages}


def const(p: float) -> CategoryModel:
    z = float(np.log(p / (1 - p)))
    return CategoryModel(["area"], [0.0], [1.0], [0.0], z)


def on_page1(p: float) -> CategoryModel:
    """p on page 1, ~0 elsewhere."""
    z = float(np.log(p / (1 - p)))
    return CategoryModel(["on_page1"], [0.0], [1.0], [z + 30], -30.0)


def model(**cats: CategoryModel) -> Model:
    models = {c: cats.get(c, const(1e-6)) for c in CATEGORIES}
    return Model(models, [], dict(MIN), dict(MARGIN), 0.5, [])


@pytest.fixture
def data(tmp_path: Path) -> Path:
    (tmp_path / "01_raw_docling").mkdir()
    (tmp_path / "01_raw_docling" / "d.json").write_text(json.dumps(doc_json(), indent=2))
    return tmp_path


def run(data: Path, m: Model, name="out") -> Path:
    path = m.save(data / "m.json")
    apply.figures(data, "test", ["d"], "01_raw_docling", data / name, path, log=lambda *_: None)
    return data / name


def test_nothing_removed_output_is_identical_to_input(data: Path):
    out = run(data, model())
    assert (out / "d.json").read_bytes() == (data / "01_raw_docling" / "d.json").read_bytes()


def test_removed_picture_format_and_provenance(data: Path):
    out = run(data, model(header_footer=on_page1(0.9)))
    src, res = doc_json(), json.loads((out / "d.json").read_text())
    removed = [p for p in res["pictures"] if p["content_layer"] == "furniture"]
    assert [p["self_ref"] for p in removed] == ["#/pictures/0", "#/pictures/1"]
    fig = res["pictures"][1]
    assert fig["captions"] == []  # caption link dropped ...
    assert res["texts"] == src["texts"]  # ... but the caption text item stays in body
    ann = fig["annotations"]
    assert ann == [{"kind": "classification", "provenance": "filter_v1:header_footer",
                    "predicted_classes": [{"class_name": "header_footer", "confidence": pytest.approx(0.9, abs=1e-3)}]}]  # fmt: skip
    # everything else unchanged, same refs, same order
    assert res["pictures"][2] == src["pictures"][2]
    for a, b in zip(res["pictures"][:2], src["pictures"][:2]):
        assert {k: v for k, v in a.items() if k not in ("content_layer", "captions", "annotations")} == {
            k: v for k, v in b.items() if k not in ("content_layer", "captions", "annotations")
        }
    assert {k: v for k, v in res.items() if k != "pictures"} == {k: v for k, v in src.items() if k != "pictures"}
    # what the benchmark reads
    assert load_predictions(out, "d") == {
        "#/pictures/0": (True, "header_footer"),
        "#/pictures/1": (True, "header_footer"),
        "#/pictures/2": (False, None),
    }


def test_pass_on_stays_in_body_with_an_annotation(data: Path):
    out = run(data, model(header_footer=on_page1(0.6), logo=on_page1(0.45)))
    res = json.loads((out / "d.json").read_text())
    p0 = res["pictures"][0]
    assert p0["content_layer"] == "body" and p0["captions"] == []
    assert res["pictures"][1]["captions"] == [{"$ref": "#/texts/0"}]
    assert p0["annotations"][0]["provenance"] == "filter_v1:pass_on"
    assert p0["annotations"][0]["predicted_classes"][0]["class_name"] == "pass_on"
    assert load_predictions(out, "d")["#/pictures/0"] == (False, "pass_on")
    assert res["pictures"][2] == doc_json()["pictures"][2]


def test_cv_is_refused_on_test(data: Path):
    with pytest.raises(SystemExit):
        apply.figures(data, "test", ["d"], "01_raw_docling", data / "out", data / "m.json", cv="company", log=lambda *_: None)
    assert not (data / "out").exists()


def test_cv_trains_each_fold_without_the_held_out_company(tmp_path: Path, monkeypatch):
    docs = ["001_A_x", "001_A_y", "002_B_x", "003_C_x"]
    (tmp_path / "01_raw_docling").mkdir()
    ann = tmp_path / "03_manual_refined" / "annotations"
    ann.mkdir(parents=True)
    for d in docs:
        (tmp_path / "01_raw_docling" / f"{d}.json").write_text(json.dumps(doc_json(d), indent=2))
        (ann / f"{d}.json").write_text(json.dumps({"pictures": {"#/pictures/0": {"furniture": "header_footer"}}}))
    seen = []

    def fake_fit(rows_by_doc, gt, keywords):
        seen.append(sorted(rows_by_doc))
        m = model()
        m.training_docs = sorted(rows_by_doc)
        return m

    used = {}
    real_apply = apply.apply_docs

    def spy(model_for, *a, **k):
        used.update({d: m.training_docs for d, m in model_for.items()})
        return real_apply(model_for, *a, **k)

    monkeypatch.setattr(apply, "fit", fake_fit)
    monkeypatch.setattr(apply, "apply_docs", spy)
    apply.figures(tmp_path, "dev", docs, "01_raw_docling", tmp_path / "out", tmp_path / "none.json", cv="company", log=lambda *_: None)
    assert len(seen) == 3
    for d, train_docs in used.items():
        assert company(d) not in {company(t) for t in train_docs}
        assert set(train_docs) == {t for t in docs if company(t) != company(d)}
    assert sorted(used) == docs


def test_errors_lists_fp_fn_and_wrong_category(data: Path):
    ann = data / "03_manual_refined" / "annotations"
    ann.mkdir(parents=True)
    truth = {"#/pictures/0": "logo", "#/pictures/1": "none", "#/pictures/2": "header_footer"}
    (ann / "d.json").write_text(json.dumps({"pictures": {r: {"furniture": v} for r, v in truth.items()}}))
    out = run(data, model(header_footer=on_page1(0.9)))
    rows = apply.errors(data, out, ["d"], data / "errors.csv", log=lambda *_: None)
    got = {r["ref"]: (r["error"], r["rule"], r["page"]) for r in rows}
    assert got == {
        "#/pictures/0": ("wrong_category", "filter_v1:header_footer", 1),
        "#/pictures/1": ("FP", "filter_v1:header_footer", 1),
        "#/pictures/2": ("FN", "keep", 2),
    }
    assert rows[0]["p_header_footer"] != ""  # probabilities come from the predictions CSV


def test_predictions_csv_keeps_other_docs_rows(data: Path):
    """A test run into the same folder doesn't overwrite the dev docs' rows."""
    (data / "01_raw_docling" / "t.json").write_text(json.dumps(doc_json(), indent=2))
    path = model().save(data / "m.json")
    out = data / "out"
    apply.figures(data, "test", ["d"], "01_raw_docling", out, path, log=lambda *_: None)
    apply.figures(data, "test", ["t"], "01_raw_docling", out, path, log=lambda *_: None)
    apply.figures(data, "test", ["t"], "01_raw_docling", out, path, log=lambda *_: None)  # rerun replaces t's rows
    with (out / apply.PREDICTIONS_CSV).open() as f:
        docs = [r["doc"] for r in csv.DictReader(f)]
    assert docs == ["d"] * 3 + ["t"] * 3


@pytest.mark.parametrize("split", ["dev", "all"])
def test_dev_and_all_need_cv(data: Path, split: str):
    path = model().save(data / "m.json")
    with pytest.raises(SystemExit, match="needs --cv company" if split == "dev" else "--split all is refused"):
        apply.figures(data, split, ["d"], "01_raw_docling", data / "out", path, log=lambda *_: None)
    assert not (data / "out").exists()


def test_errors_missing_ref_is_a_clear_exit(data: Path):
    ann = data / "03_manual_refined" / "annotations"
    ann.mkdir(parents=True)
    (ann / "d.json").write_text(json.dumps({"pictures": {"#/pictures/9": {"furniture": "logo"}}}))
    out = run(data, model())
    with pytest.raises(SystemExit, match="#/pictures/9 not in prediction"):
        apply.errors(data, out, ["d"], data / "errors.csv", log=lambda *_: None)


def test_cli_refuses_model_with_cv(tmp_path: Path, monkeypatch, capsys):
    from src.filtering.__main__ import main

    monkeypatch.setattr("sys.argv", ["x", "--data", str(tmp_path), "figures", "--split", "dev", "--cv", "company", "--model", "m.json"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and "--model can't be used with --cv" in capsys.readouterr().err
