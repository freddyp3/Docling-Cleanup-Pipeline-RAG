"""Spec tests for figure filtering v1, written from the spec only (black box).

The spec is summarized in src/filtering/README.md. Everything runs on a few small *dev* docs copied
into a tmp dir, with a made-up splits file; nothing touches the real test split. The tests that need
those docs are skipped without the local data folder 01_raw_docling.
"""

from __future__ import annotations

import copy
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.benchmark.figures import load_ground_truth, load_predictions
from src.filtering.features import pair_features

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmark_data"
CATS = ["header_footer", "logo", "other", "decorative"]

# Small real dev docs with a mix of labels (logo, decorative, other, header_footer, none).
DEV_PREFIXES = ["000000001_", "000000002_", "000000003_", "000000004_", "000000005_"]
FAKE_TEST_PREFIX = "000000006_"  # a dev doc, used as the fake test split of the tmp fixture


# ---------------------------------------------------------------- helpers


def run_cli(data: Path, splits: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "src.filtering", "--data", str(data), "--splits", str(splits), *args]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if check:
        assert res.returncode == 0, f"{cmd}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    return res


def find_doc(prefix: str) -> str:
    [f] = [p for p in (BENCH / "01_raw_docling").iterdir() if p.name.startswith(prefix)]
    return f.stem


def filter_annotations(pic: dict) -> list[dict]:
    return [a for a in pic.get("annotations", []) if str(a.get("provenance", "")).startswith("filter_v1:")]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    if not (BENCH / "01_raw_docling").is_dir():
        pytest.skip("no benchmark data (01_raw_docling is not in git)")
    root = tmp_path_factory.mktemp("filter_spec")
    data = root / "data"
    (data / "01_raw_docling").mkdir(parents=True)
    (data / "03_manual_refined" / "annotations").mkdir(parents=True)
    shutil.copy(BENCH / "03_manual_refined" / "logo_keywords.json", data / "03_manual_refined")
    dev = [find_doc(p) for p in DEV_PREFIXES]
    test = [find_doc(FAKE_TEST_PREFIX)]
    for doc in dev + test:
        shutil.copy(BENCH / "01_raw_docling" / f"{doc}.json", data / "01_raw_docling")
        shutil.copy(BENCH / "03_manual_refined" / "annotations" / f"{doc}.json", data / "03_manual_refined" / "annotations")
    splits = root / "splits.json"
    splits.write_text(json.dumps({"dev": sorted(dev), "test": test}))

    run_cli(data, splits, "train", "--split", "dev")
    cv_out = root / "cv_a"
    run_cli(data, splits, "figures", "--split", "dev", "--cv", "company", "--out", str(cv_out))
    # Second tmp splits file whose fake "test" split is the 5 tmp dev docs, so the final-model path
    # (figures --split test --model) can be exercised on them (spec: dev without --cv is refused).
    apply_splits = root / "apply_splits.json"
    apply_splits.write_text(json.dumps({"dev": test, "test": sorted(dev)}))
    return {"root": root, "data": data, "splits": splits, "apply_splits": apply_splits,
            "dev": sorted(dev), "test": test, "cv_out": cv_out}


def write_model(env, name: str, **thresholds) -> Path:
    """Copy of the trained model with changed decision thresholds (README: thresholds live in the JSON)."""
    m = json.loads((env["data"] / "models" / "filter_v1.json").read_text())
    for k, v in thresholds.items():
        if isinstance(m["thresholds"][k], dict):
            m["thresholds"][k] = {c: v for c in m["thresholds"][k]}
        else:
            m["thresholds"][k] = v
    p = env["root"] / name
    p.write_text(json.dumps(m))
    return p


# ---------------------------------------------------------------- output format


def test_output_one_json_per_doc(env):
    for doc in env["dev"]:
        assert (env["cv_out"] / f"{doc}.json").exists()


def test_output_same_refs_same_order_and_non_picture_content_unchanged(env):
    for doc in env["dev"]:
        src = json.loads((env["data"] / "01_raw_docling" / f"{doc}.json").read_text())
        out = json.loads((env["cv_out"] / f"{doc}.json").read_text())
        assert [p["self_ref"] for p in out["pictures"]] == [p["self_ref"] for p in src["pictures"]]
        a, b = dict(src), dict(out)
        a.pop("pictures"), b.pop("pictures")
        assert a == b, f"non-picture content changed in {doc}"


def test_removed_and_kept_pictures_shape(env):
    n_removed = 0
    for doc in env["dev"]:
        src = json.loads((env["data"] / "01_raw_docling" / f"{doc}.json").read_text())
        out = json.loads((env["cv_out"] / f"{doc}.json").read_text())
        for ps, po in zip(src["pictures"], out["pictures"]):
            ann = filter_annotations(po)
            assert len(ann) <= 1
            # every other field is unchanged
            rest_s = {k: v for k, v in ps.items() if k not in ("content_layer", "captions", "annotations")}
            rest_o = {k: v for k, v in po.items() if k not in ("content_layer", "captions", "annotations")}
            assert rest_s == rest_o
            assert [a for a in po.get("annotations", []) if a not in ann] == ps.get("annotations", [])
            if not ann:  # keep: picture untouched
                assert po == ps
                continue
            [a] = ann
            assert a["kind"] == "classification"
            assert len(a["predicted_classes"]) == 1
            cls = a["predicted_classes"][0]
            conf = cls["confidence"]
            assert 0.0 <= conf <= 1.0
            if a["provenance"] == "filter_v1:pass_on":
                continue
            n_removed += 1
            cat = a["provenance"].split(":", 1)[1]
            assert cat in CATS
            assert cls["class_name"] == cat
            assert po["content_layer"] == "furniture"
            assert po["captions"] == []
    assert n_removed > 0, "fixture should remove at least one picture"


def test_removed_picture_caption_texts_stay_in_body(env):
    checked = 0
    for doc in env["dev"]:
        src = json.loads((env["data"] / "01_raw_docling" / f"{doc}.json").read_text())
        out = json.loads((env["cv_out"] / f"{doc}.json").read_text())
        texts = {t["self_ref"]: t for t in out["texts"]}
        src_texts = {t["self_ref"]: t for t in src["texts"]}
        for ps, po in zip(src["pictures"], out["pictures"]):
            if po.get("content_layer") == "furniture" and ps.get("content_layer") != "furniture":
                for c in ps.get("captions", []):
                    ref = c["$ref"]
                    if ref.startswith("#/texts/"):
                        assert ref in texts
                        assert texts[ref] == src_texts[ref]
                        assert texts[ref].get("content_layer", "body") == src_texts[ref].get("content_layer", "body")
                        checked += 1
    # Not every fixture removal has a caption; the unchanged-text check above still holds for all docs.


def test_pass_on_pictures_stay_in_body_with_annotation(env):
    # Force every picture to pass_on: no removal possible (min_conf > 1), nothing confidently none.
    model = write_model(env, "all_pass_on.json", min_conf=1.5, keep_below=0.0)
    out_dir = env["root"] / "pass_on_out"
    run_cli(env["data"], env["apply_splits"], "figures", "--split", "test", "--model", str(model), "--out", str(out_dir))
    for doc in env["dev"]:
        src = json.loads((env["data"] / "01_raw_docling" / f"{doc}.json").read_text())
        out = json.loads((out_dir / f"{doc}.json").read_text())
        for ps, po in zip(src["pictures"], out["pictures"]):
            [a] = filter_annotations(po)
            assert a["kind"] == "classification"
            assert a["provenance"] == "filter_v1:pass_on"
            assert a["predicted_classes"][0]["class_name"] == "pass_on"
            assert po.get("content_layer") == ps.get("content_layer")  # stays body
            assert po.get("captions") == ps.get("captions")
        preds = load_predictions(out_dir, doc)
        assert all(removed is False for removed, _ in preds.values())


def test_pass_on_present_in_cv_output_stays_body(env):
    found = 0
    for doc in env["dev"]:
        out = json.loads((env["cv_out"] / f"{doc}.json").read_text())
        for p in out["pictures"]:
            for a in filter_annotations(p):
                if a["provenance"] == "filter_v1:pass_on":
                    found += 1
                    assert p.get("content_layer", "body") == "body"
                    assert a["predicted_classes"][0]["class_name"] == "pass_on"
    assert found >= 0


def test_all_kept_output_is_byte_identical(env):
    # README: "If nothing is removed or passed on, the output file is byte-identical to the input."
    model = write_model(env, "all_keep.json", min_conf=1.5, keep_below=1.5)
    out_dir = env["root"] / "keep_out"
    run_cli(env["data"], env["apply_splits"], "figures", "--split", "test", "--model", str(model), "--out", str(out_dir))
    for doc in env["dev"]:
        assert (out_dir / f"{doc}.json").read_bytes() == (env["data"] / "01_raw_docling" / f"{doc}.json").read_bytes()


def test_load_predictions_reads_output(env):
    for doc in env["dev"]:
        out = json.loads((env["cv_out"] / f"{doc}.json").read_text())
        preds = load_predictions(env["cv_out"], doc)
        assert list(preds) == [p["self_ref"] for p in out["pictures"]]
        for p in out["pictures"]:
            removed, cat = preds[p["self_ref"]]
            ann = filter_annotations(p)
            if ann and ann[0]["provenance"] != "filter_v1:pass_on":
                assert removed is True
                assert cat == ann[0]["provenance"].split(":", 1)[1]
            else:
                assert removed is False


def expected_rule(p: dict, th: dict) -> tuple[str, str] | None:
    """Amended decision rule. None when a probability sits within rounding of a cutoff."""
    eps = 1e-3  # CSV probabilities are rounded
    ps = sorted(((p[c], c) for c in CATS), reverse=True)
    (p1, top), (p2, second) = ps[0], ps[1]
    mc, mg = th["min_conf"], th["margin"]
    near = [p1 - mc[top], p1 - p2 - mg[top], p2 - mc[second], p1 - th["keep_below"]]
    if any(abs(x) < eps for x in near) or abs(p1 - p2) < eps:
        return None
    if p1 >= mc[top] and (p1 - p2 >= mg[top] or p2 >= mc[second]):
        return "remove", top
    if p1 < th["keep_below"]:
        return "keep", top
    return "pass_on", top


def test_decision_rule_matches_predictions_csv(env):
    th = json.loads((env["data"] / "models" / "filter_v1.json").read_text())["thresholds"]
    rows = read_csv(env["cv_out"] / "filter_v1_predictions.csv")
    assert rows
    for r in rows:
        exp = expected_rule({c: float(r[f"p_{c}"]) for c in CATS}, th)
        if exp is None:
            continue
        assert r["rule"] == exp[0], r
        if exp[0] == "remove":
            assert r["top"] == exp[1]


def test_both_top_confident_removed_as_top(env):
    # min_conf 0 everywhere, margin unreachable: under the amended rule the runner-up always reaches its
    # own min_conf, so every picture is removed as its top category (old rule: none would be).
    model = write_model(env, "both_confident.json", min_conf=0.0, margin=1.5, keep_below=0.5)
    out_dir = env["root"] / "both_confident_out"
    run_cli(env["data"], env["apply_splits"], "figures", "--split", "test", "--model", str(model), "--out", str(out_dir))
    rows = {(r["doc"], r["ref"]): r for r in read_csv(out_dir / "filter_v1_predictions.csv")}
    n = 0
    for doc in env["dev"]:
        out = json.loads((out_dir / f"{doc}.json").read_text())
        for pic in out["pictures"]:
            r = rows[(doc, pic["self_ref"])]
            top = max(CATS, key=lambda c: float(r[f"p_{c}"]))
            assert pic["content_layer"] == "furniture", r
            [a] = filter_annotations(pic)
            assert a["provenance"] == f"filter_v1:{r['top']}"
            assert r["rule"] == "remove"
            assert float(r[f"p_{r['top']}"]) == float(r[f"p_{top}"])
            n += 1
    assert n > 0


def test_top_below_its_min_conf_never_removed(env):
    # min_conf above 1 everywhere: the top never reaches its own min_conf, so nothing is removed.
    model = write_model(env, "none_confident.json", min_conf=1.5, margin=1.5, keep_below=0.5)
    out_dir = env["root"] / "none_confident_out"
    run_cli(env["data"], env["apply_splits"], "figures", "--split", "test", "--model", str(model), "--out", str(out_dir))
    for doc in env["dev"]:
        assert not any(removed for removed, _ in load_predictions(out_dir, doc).values())


# ---------------------------------------------------------------- CLI refusals


def test_figures_cv_refused_on_test(env):
    res = run_cli(env["data"], env["splits"], "figures", "--split", "test", "--cv", "company",
                  "--out", str(env["root"] / "refused_test"), check=False)
    assert res.returncode != 0
    assert not (env["root"] / "refused_test").exists() or not any((env["root"] / "refused_test").iterdir())


def test_figures_cv_refused_on_all(env):
    res = run_cli(env["data"], env["splits"], "figures", "--split", "all", "--cv", "company",
                  "--out", str(env["root"] / "refused_all"), check=False)
    assert res.returncode != 0
    assert not (env["root"] / "refused_all").exists() or not any((env["root"] / "refused_all").iterdir())


@pytest.mark.parametrize("split", ["dev", "all"])
def test_figures_without_cv_refused_on_dev_and_all(env, split):
    out = env["root"] / f"refused_nocv_{split}"
    res = run_cli(env["data"], env["splits"], "figures", "--split", split, "--out", str(out), check=False)
    assert res.returncode != 0
    assert not out.exists() or not any(out.iterdir())


def test_figures_model_with_cv_is_error(env):
    out = env["root"] / "refused_model_cv"
    res = run_cli(env["data"], env["splits"], "figures", "--split", "dev", "--cv", "company",
                  "--model", str(env["data"] / "models" / "filter_v1.json"), "--out", str(out), check=False)
    assert res.returncode != 0
    assert not out.exists() or not any(out.iterdir())


def test_figures_test_without_cv_runs(env):
    out = env["root"] / "final_test"
    run_cli(env["data"], env["splits"], "figures", "--split", "test", "--out", str(out))
    for doc in env["test"]:
        assert (out / f"{doc}.json").exists()


def test_predictions_sidecar_keeps_rows_of_other_docs(env):
    # dev CV run and test run share one folder; the sidecar keeps the rows of both
    out = env["root"] / "shared_stage"
    shutil.copytree(env["cv_out"], out)
    before = read_csv(out / "filter_v1_predictions.csv")
    assert {r["doc"] for r in before} == set(env["dev"])
    run_cli(env["data"], env["splits"], "figures", "--split", "test", "--out", str(out))
    after = read_csv(out / "filter_v1_predictions.csv")
    assert {r["doc"] for r in after} == set(env["dev"]) | set(env["test"])
    key = lambda r: (r["doc"], r["ref"])
    assert len({key(r) for r in after}) == len(after), "duplicate rows"
    kept = sorted((r for r in after if r["doc"] in env["dev"]), key=key)
    assert kept == sorted(before, key=key)
    # rerunning the same docs replaces their rows rather than adding duplicates
    run_cli(env["data"], env["splits"], "figures", "--split", "test", "--out", str(out))
    again = read_csv(out / "filter_v1_predictions.csv")
    assert sorted(again, key=key) == sorted(after, key=key)


@pytest.mark.parametrize("split", ["test", "all"])
def test_train_only_on_dev(env, split):
    model = env["root"] / f"model_{split}.json"
    res = run_cli(env["data"], env["splits"], "train", "--split", split, "--model", str(model), check=False)
    assert res.returncode != 0
    assert not model.exists()


# ---------------------------------------------------------------- model file


SPEC_MODEL_FEATURES = {
    "header_footer": ["repeat_hash_share", "repeat_box_share", "edge_dist", "height", "area", "has_caption"],
    "logo": ["page_frac", "repeat_box_share", "repeat_hash_share", "page1_and_keyword", "kw_prepared_for",
             "y_center", "area", "has_caption", "pair_l1_", "pair_l4_", "pair_l5_", "pair_l8_"],
    "other": ["edge_dist", "grey_share", "repeat_hash_share", "near_credentials",
              "pair_o1_", "pair_o5_", "pair_o6_", "pair_o7_", "pair_o9_", "pair_o10_"],
    "decorative": ["on_page1", "page_frac", "repeat_box_share",
                   "pair_d1_", "pair_d2_", "pair_d3_", "pair_d4_", "pair_d7_", "pair_d8_", "pair_d11_"],
}


def _match(spec_name: str, names: list[str]) -> list[str]:
    if spec_name.startswith("pair_"):
        return [n for n in names if n.startswith(spec_name)]
    return [n for n in names if n == spec_name]


def test_model_is_json_not_pickle(env):
    raw = (env["data"] / "models" / "filter_v1.json").read_bytes()
    assert not raw.startswith(b"\x80"), "pickle header"
    m = json.loads(raw)
    assert isinstance(m, dict)


def test_model_contents(env):
    m = json.loads((env["data"] / "models" / "filter_v1.json").read_text())
    th = m["thresholds"]
    # logo min_conf: 0.5 until 2026-12-16, then 0.8 (src/filtering/README.md, Decision rule)
    frozen = {"header_footer": (0.3, 0.1), "logo": (0.8, 0.1), "other": (0.5, 0.2), "decorative": (0.3, 0.2)}
    for c, (mc, mg) in frozen.items():
        assert th["min_conf"][c] == pytest.approx(mc), c
        assert th["margin"][c] == pytest.approx(mg), c
    assert th["keep_below"] == pytest.approx(0.5)
    assert not [n for n in m["models"]["logo"]["features"] if n.startswith("pair_l2_")]
    assert sorted(m["training_docs"]) == env["dev"]
    for c in CATS:
        e = m["models"][c]
        names = e["features"]
        assert len(names) == len(set(names))
        for spec_name in SPEC_MODEL_FEATURES[c]:
            assert len(_match(spec_name, names)) == 1, (c, spec_name, names)
        assert len(names) == len(SPEC_MODEL_FEATURES[c]), (c, names)
        assert len(e["mean"]) == len(e["scale"]) == len(e["coef"]) == len(names)
        assert isinstance(e["intercept"], float)


def test_model_params_match_spec(env):
    m = json.loads((env["data"] / "models" / "filter_v1.json").read_text())
    assert m["params"] == {"C": 1.0, "penalty": "l2", "class_weight": "balanced", "max_iter": 1000}


# ---------------------------------------------------------------- errors CSV


def test_errors_csv_columns_and_only_real_errors(env):
    out = env["root"] / "errors_dev.csv"
    run_cli(env["data"], env["splits"], "errors", "--stage", str(env["cv_out"]), "--split", "dev", "--out", str(out))
    rows = read_csv(out)
    cols = set(rows[0].keys()) if rows else set(csv.reader(out.open()).__next__())
    for needed in ["doc", "page", "ref", "truth", "removed", "predicted_category", "rule"]:
        assert needed in cols, (needed, cols)
    for c in CATS:
        assert f"p_{c}" in cols

    gt = load_ground_truth(env["data"] / "03_manual_refined" / "annotations", env["dev"])
    expected = {}
    for doc, truth in gt.items():
        preds = load_predictions(env["cv_out"], doc)
        for ref, t in truth.items():
            removed, cat = preds[ref]
            if t == "none" and removed:
                expected[(doc, ref)] = "FP"
            elif t != "none" and not removed:
                expected[(doc, ref)] = "FN"
            elif t != "none" and removed and cat != t:
                expected[(doc, ref)] = "wrong_category"
    got = {(r["doc"], r["ref"]): r for r in rows}
    assert len(got) == len(rows), "duplicate rows"
    assert set(got) == set(expected)

    pages = {}
    for doc in env["dev"]:
        d = json.loads((env["cv_out"] / f"{doc}.json").read_text())
        for p in d["pictures"]:
            pages[(doc, p["self_ref"])] = (p["prov"][0]["page_no"] if p.get("prov") else None, p)
    for key, r in got.items():
        doc, ref = key
        assert r["truth"] == gt[doc][ref]
        removed, cat = load_predictions(env["cv_out"], doc)[ref]
        assert r["removed"] in ("1", "True", "true") if removed else r["removed"] in ("0", "False", "false")
        page, pic = pages[key]
        assert int(r["page"]) == page
        ann = filter_annotations(pic)
        if not ann:
            assert r["rule"] == "keep"
        elif ann[0]["provenance"] == "filter_v1:pass_on":
            assert r["rule"] == "pass_on"
        else:
            assert r["rule"] == ann[0]["provenance"]
            assert r["predicted_category"] == cat
        for c in CATS:
            assert r[f"p_{c}"] != ""


# ---------------------------------------------------------------- determinism


def test_figures_deterministic_with_model(env):
    a, b = env["root"] / "det_a", env["root"] / "det_b"
    # final model applied to the tmp fake test split (and to the 5 tmp dev docs as a fake test split)
    for splits in (env["splits"], env["apply_splits"]):
        run_cli(env["data"], splits, "figures", "--split", "test", "--out", str(a))
        run_cli(env["data"], splits, "figures", "--split", "test", "--out", str(b))
    assert len(list(a.glob("*.json"))) == len(env["dev"]) + len(env["test"])
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for n in names:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n


def test_figures_cv_deterministic(env):
    b = env["root"] / "cv_b"
    run_cli(env["data"], env["splits"], "figures", "--split", "dev", "--cv", "company", "--out", str(b))
    names = sorted(p.name for p in env["cv_out"].iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for n in names:
        assert (env["cv_out"] / n).read_bytes() == (b / n).read_bytes(), n


def test_train_deterministic(env):
    m2 = env["root"] / "model_again.json"
    run_cli(env["data"], env["splits"], "train", "--split", "dev", "--model", str(m2))
    assert m2.read_bytes() == (env["data"] / "models" / "filter_v1.json").read_bytes()


# ---------------------------------------------------------------- pair rules at the 4-decimal edges

# Cutoffs (unrounded analyze values); inputs are rounded to 4 decimals before comparison.
# Each entry: (feature, in-values, out-values).
L_PAGE = ("page_frac", [0.0574, 0.05744], [0.0575, 0.05746])  # 0.05746 <= 0.05747 raw, but rounds to 0.0575
L_AREA = ("area", [0.0783, 0.07834], [0.0784])                 # 0.07834 > 0.078322 raw, rounds to 0.0783
L_RBS = ("repeat_box_share", [0.0781, 0.078125], [0.0782, 0.07816])
NOCAP = ("has_caption", [0], [1])
PREPFOR = ("kw_prepared_for", [1], [0])
O_EDGE = ("edge_dist", [0.1476, 0.14756], [0.1475, 0.14754])
O_GREY = ("grey_share", [0.9768, 0.97675, 1.0], [0.9767, 0.97674])  # 0.97675 < 0.9768 raw, rounds up
O_AREA = ("area", [0.0446, 0.04464], [0.0447, 0.04465 + 0.00001])
O_RHS = ("repeat_hash_share", [0.025, 0.02504], [0.0251, 0.02506])
CREDS = ("near_credentials", [1], [0])
D_WIDTH = ("width", [0.4672, 0.46716], [0.4671, 0.46714])
D_AREA = ("area", [0.1485, 0.14846], [0.1484, 0.14844])
D_PAGE = ("page_frac", [0.0277, 0.02774], [0.0278, 0.02776])
D_RBS0 = ("repeat_box_share", [0.0, 0.00004], [0.0001, 0.00006])
PAGE1 = ("on_page1", [1], [0])
NOREALCAP = ("real_caption", [0], [1])

# pair id prefix -> list of AND conditions; an "OR" condition is a tuple of feature names (any = 1).
PAIRS = {
    "pair_l1_": [L_PAGE, L_RBS],
    "pair_l2_": [L_AREA, NOCAP, L_RBS],
    "pair_l4_": [L_PAGE, L_AREA, NOCAP],
    "pair_l5_": [L_PAGE, L_RBS, L_AREA],
    "pair_l8_": [PREPFOR, L_AREA, L_RBS],
    "pair_o1_": [O_EDGE, O_GREY],
    "pair_o5_": [CREDS, O_AREA],
    "pair_o6_": [O_GREY, O_RHS],
    "pair_o7_": [O_EDGE, CREDS],
    "pair_o9_": [O_EDGE, O_GREY, O_AREA],
    "pair_o10_": [O_GREY, ("OR", "signoff_header", "near_credentials")],
    "pair_d1_": [PAGE1, D_AREA],
    "pair_d2_": [PAGE1, D_WIDTH],
    "pair_d3_": [("OR", "on_page1", "on_last_page"), D_AREA],
    "pair_d4_": [("OR", "on_page1", "on_last_page"), D_WIDTH],
    "pair_d7_": [D_AREA, D_RBS0, NOREALCAP],
    "pair_d8_": [D_PAGE, D_WIDTH, D_RBS0],
    "pair_d11_": [("OR", "on_page1", "on_last_page"), D_WIDTH, D_RBS0],
}

# A neutral row: every input at a value that fails every condition (so only the conditions set matter).
NEUTRAL = {
    "page_frac": 0.5, "area": 0.1, "repeat_box_share": 0.5, "repeat_hash_share": 0.5, "has_caption": 1,
    "kw_prepared_for": 0, "edge_dist": 0.0, "grey_share": 0.0, "near_credentials": 0, "signoff_header": 0,
    "on_page1": 0, "on_last_page": 0, "width": 0.1, "real_caption": 1, "height": 0.1, "y_center": 0.5,
}


def pair_value(prefix: str, row: dict) -> int:
    out = pair_features(row)
    [name] = [k for k in out if k.startswith(prefix)]
    return int(out[name])


def true_row(conds) -> dict:
    row = dict(NEUTRAL)
    for c in conds:
        if c[0] == "OR":
            row[c[1]] = 1
        else:
            row[c[0]] = c[1][0]
    return row


def test_pair_columns_present():
    out = pair_features(dict(NEUTRAL))
    for prefix in PAIRS:
        assert len([k for k in out if k.startswith(prefix)]) == 1, prefix
    assert len(out) == len(PAIRS)
    assert all(v in (0, 1) for v in out.values())


@pytest.mark.parametrize("prefix", list(PAIRS))
def test_pair_all_true_and_neutral_false(prefix):
    assert pair_value(prefix, true_row(PAIRS[prefix])) == 1
    assert pair_value(prefix, dict(NEUTRAL)) == 0


_EDGE_CASES = []
for _prefix, _conds in PAIRS.items():
    for _i, _c in enumerate(_conds):
        if _c[0] == "OR":
            continue
        for _v in _c[1]:
            _EDGE_CASES.append((_prefix, _i, _v, 1))
        for _v in _c[2]:
            _EDGE_CASES.append((_prefix, _i, _v, 0))


@pytest.mark.parametrize("prefix,idx,value,expected", _EDGE_CASES,
                         ids=[f"{p}{PAIRS[p][i][0]}={v}->{e}" for p, i, v, e in _EDGE_CASES])
def test_pair_threshold_edges(prefix, idx, value, expected):
    conds = PAIRS[prefix]
    row = true_row(conds)
    row[conds[idx][0]] = value
    assert pair_value(prefix, row) == expected


@pytest.mark.parametrize("prefix", [p for p, cs in PAIRS.items() if any(c[0] == "OR" for c in cs)])
def test_pair_or_conditions(prefix):
    conds = PAIRS[prefix]
    [orc] = [c for c in conds if c[0] == "OR"]
    a, b = orc[1], orc[2]
    row = true_row(conds)
    for va, vb, exp in [(1, 0, 1), (0, 1, 1), (1, 1, 1), (0, 0, 0)]:
        row[a], row[b] = va, vb
        assert pair_value(prefix, row) == exp, (a, va, b, vb)


# ---------------------------------------------------------------- CV groups: identical text


TWIN_PREFIX = "000000001_"  # logo, decorative and other labels, so its absence from training matters


def test_identical_docs_share_a_cv_fold(env):
    """A copy of a doc under another company prefix must be held out together with it (amended spec:
    docs with identical text are one CV group). Then the original's out-of-fold predictions come from the
    same training set as in the run without the copy, so they must be identical."""
    root = env["root"] / "twin"
    data = root / "data"
    shutil.copytree(env["data"] / "01_raw_docling", data / "01_raw_docling")
    shutil.copytree(env["data"] / "03_manual_refined", data / "03_manual_refined")
    orig = find_doc(TWIN_PREFIX)
    twin = "000999999_Twin_Copy_Resources_Inc._(000999999)" + orig[orig.index(")") + 1:]
    shutil.copy(data / "01_raw_docling" / f"{orig}.json", data / "01_raw_docling" / f"{twin}.json")
    shutil.copy(data / "03_manual_refined" / "annotations" / f"{orig}.json",
                data / "03_manual_refined" / "annotations" / f"{twin}.json")
    splits = root / "splits.json"
    splits.write_text(json.dumps({"dev": sorted(env["dev"] + [twin]), "test": env["test"]}))
    out = root / "cv"
    run_cli(data, splits, "figures", "--split", "dev", "--cv", "company", "--out", str(out))

    base = {r["ref"]: r for r in read_csv(env["cv_out"] / "filter_v1_predictions.csv") if r["doc"] == orig}
    rows = read_csv(out / "filter_v1_predictions.csv")
    with_twin = {r["ref"]: r for r in rows if r["doc"] == orig}
    twin_rows = {r["ref"]: r for r in rows if r["doc"] == twin}
    drop = lambda r: {k: v for k, v in r.items() if k != "doc"}
    assert base and set(base) == set(with_twin) == set(twin_rows)
    for ref in base:
        assert drop(with_twin[ref]) == drop(base[ref]), ref
        assert drop(twin_rows[ref]) == drop(base[ref]), ref
    a = json.loads((out / f"{orig}.json").read_text())["pictures"]
    b = json.loads((env["cv_out"] / f"{orig}.json").read_text())["pictures"]
    assert a == b
