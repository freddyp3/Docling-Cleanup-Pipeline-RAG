import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.benchmark.figures import load_ground_truth, score_stage
from src.filtering import apply, tuning
from src.filtering.model import CATEGORIES, KEEP_BELOW, MARGIN, MIN_CONF, MODEL_FEATURES, decide
from tests.test_filtering_model import doc_json

LABELS = np.array(["header_footer", "logo", "none", "other", "decorative"], dtype=object)


def test_vectorised_decisions_match_decide():
    rng = np.random.default_rng(1)
    p = rng.random((400, 4))
    p[:20] = [0.6, 0.6, 0.1, 0.1]  # ties go to CATEGORIES order, as in decide
    p[20:40] = [0.7, 0.5, 0.0, 0.0]  # margin exactly 0.2
    mc = {"header_footer": 0.4, "logo": 0.8, "other": 0.5, "decorative": 0.3}
    mg = {"header_footer": 0.0, "logo": 0.2, "other": 0.1, "decorative": 0.5}
    top, removed, pass_on = tuning.decisions(p, mc, mg, 0.45)
    for i in range(len(p)):
        rule, cat, _ = decide({c: float(p[i, j]) for j, c in enumerate(CATEGORIES)}, mc, mg, 0.45)
        assert CATEGORIES[top[i]] == cat
        assert (bool(removed[i]), bool(pass_on[i])) == (rule == "remove", rule == "pass_on")


def oof(rows: list[tuple[str, list[float]]]) -> tuning.OOF:
    return tuning.OOF([("d", str(i)) for i in range(len(rows))], np.array([t for t, _ in rows], dtype=object), np.array([p for _, p in rows]))


def test_score_counts_like_the_benchmark():
    o = oof([
        ("header_footer", [0.9, 0.1, 0.0, 0.0]),  # TP, correct category
        ("logo", [0.9, 0.1, 0.0, 0.0]),  # TP, wrong category
        ("none", [0.0, 0.9, 0.0, 0.0]),  # FP as logo
        ("other", [0.0, 0.0, 0.6, 0.45]),  # pass_on: FN
        ("decorative", [0.0, 0.0, 0.0, 0.1]),  # keep: FN
        ("none", [0.1, 0.0, 0.0, 0.0]),  # TN
    ])  # fmt: skip
    s = tuning.score(o, {c: 0.5 for c in CATEGORIES}, {c: 0.2 for c in CATEGORIES}, 0.5)
    assert (s["tp"], s["fp"], s["fn"], s["pass_on"]) == (2, 1, 2, 1)
    assert s["header_footer_P"] == 0.5 and s["header_footer_Rcc"] == 1.0 and s["header_footer_R"] == 1.0
    assert s["logo_R"] == 1.0 and s["logo_Rcc"] == 0.0 and s["logo_P"] == 0.0  # removed, but as header_footer
    assert s["other_R"] == 0.0 and s["decorative_F1cc"] == 0.0
    assert s["mean_cat_F1"] == pytest.approx((2 * 0.5 * 1.0 / 1.5) / 4)


def test_sweep_rows_and_best_settings():
    rng = np.random.default_rng(2)
    o = tuning.OOF([("d", str(i)) for i in range(300)], rng.choice(LABELS, 300), rng.random((300, 4)))
    rows = tuning.sweep(o)
    n_grid = len(tuning.MIN_CONF_GRID) * len(tuning.MARGIN_GRID)
    assert len(rows) == 1 + len(tuning.KEEP_BELOW_GRID) + len(CATEGORIES) * n_grid
    assert rows[0]["varied"] == "default"
    assert {k: rows[0][k] for k in ("tp", "fp", "fn")} == {k: tuning.score(o, MIN_CONF, MARGIN, KEEP_BELOW)[k] for k in ("tp", "fp", "fn")}
    for obj in tuning.OBJECTIVES:
        top, combo = tuning.best_settings(o, rows, obj)
        assert top and top[0][obj] == max(r[obj] for r in rows if r["varied"] != "default")
        for c in CATEGORIES:  # the combination takes each category's best own setting
            best = max(r[obj] for r in rows if r["varied"] == c)
            mine = [r for r in rows if r["varied"] == c and r[f"{c}_min_conf"] == combo[f"{c}_min_conf"] and r[f"{c}_margin"] == combo[f"{c}_margin"]]
            assert mine[0][obj] == best


def test_cutoff_rows_by_hand():
    o = oof([
        ("header_footer", [0.35, 0.0, 0.0, 0.0]),  # over v1's header_footer cutoff (0.3)
        ("logo", [0.0, 0.85, 0.0, 0.0]),  # over v1's logo cutoff (0.8)
        ("decorative", [0.0, 0.4, 0.0, 0.45]),  # misses the margin: removed only if the runner-up reaches the cutoff too
        ("none", [0.0, 0.6, 0.0, 0.0]),  # under v1's logo cutoff (0.8)
        ("none", [0.0, 0.0, 0.0, 0.0]),
    ])  # fmt: skip
    rows = {r["cutoff"]: r for r in tuning.cutoff_rows(o)}
    assert list(rows) == ["v1", *tuning.CUTOFF_GRID]
    assert (tuning.CUTOFF_GRID[0], tuning.CUTOFF_GRID[-1], len(tuning.CUTOFF_GRID)) == (0.05, 0.95, 19)
    counts = {c: tuple(r[k] for k in ("tp", "fp", "fn", "tn")) for c, r in rows.items()}
    assert counts["v1"] == (2, 0, 1, 2)
    assert counts[0.05] == counts[0.35] == (3, 1, 0, 1)
    assert counts[0.4] == (2, 1, 1, 1)
    assert counts[0.45] == counts[0.6] == (1, 1, 2, 1)
    assert counts[0.65] == counts[0.85] == (1, 0, 2, 2)
    assert counts[0.95] == (0, 0, 3, 2)
    assert (rows[0.05]["recall"], rows[0.05]["fpr"], rows[0.05]["precision"]) == (1.0, 0.5, 0.75)  # 1 of 2 real figures removed
    assert (rows[0.95]["recall"], rows[0.95]["fpr"], rows[0.95]["precision"]) == (0.0, 0.0, None)  # nothing removed


def test_ablation_runs_drop_one_thing_each():
    runs = dict(tuning.ablation_runs())
    assert runs["full"] == MODEL_FEATURES
    assert all(not f.startswith("pair_") for fs in runs["no pairs (all categories)"].values() for f in fs)
    assert "header_footer: no pairs" not in runs  # it has no pairs
    for c, feats in MODEL_FEATURES.items():
        for f in feats:
            r = runs[f"{c}: drop {f}"]
            assert r[c] == [x for x in feats if x != f]
            assert all(r[o] == MODEL_FEATURES[o] for o in CATEGORIES if o != c)
    assert len(runs) == 2 + 3 + sum(len(f) for f in MODEL_FEATURES.values())


# ---------- end to end on a tiny dev set ----------


@pytest.fixture
def dev(tmp_path: Path) -> tuple[Path, list[str]]:
    """4 docs from 3 companies; picture 0 (page-1 header) is header_footer, the rest none."""
    docs = ["001_A_x", "001_A_y", "002_B_x", "003_C_x"]
    (tmp_path / "01_raw_docling").mkdir()
    ann = tmp_path / "03_manual_refined" / "annotations"
    ann.mkdir(parents=True)
    for d in docs:
        (tmp_path / "01_raw_docling" / f"{d}.json").write_text(json.dumps(doc_json(d), indent=2))
        pics = {"#/pictures/0": "header_footer", "#/pictures/1": "none", "#/pictures/2": "none"}
        (ann / f"{d}.json").write_text(json.dumps({"pictures": {r: {"furniture": v} for r, v in pics.items()}}))
    return tmp_path, docs


def test_oof_probabilities_equal_figures_cv(dev):
    data, docs = dev
    apply.figures(data, "dev", docs, "01_raw_docling", data / "cv", data / "none.json", cv="company", log=lambda *_: None)
    with (data / "cv" / apply.PREDICTIONS_CSV).open() as f:
        written = {(r["doc"], r["ref"]): [float(r[f"p_{c}"]) for c in CATEGORIES] for r in csv.DictReader(f)}
    o = tuning.load_cv(data, docs, log=lambda *_: None).oof()
    assert sorted(o.keys) == sorted(written)
    for k, p in zip(o.keys, o.p):
        assert np.round(p, 4) == pytest.approx(written[k], abs=1e-9)


def test_tune_and_ablate_write_outputs(dev):
    data, docs = dev
    csv_path, md = tuning.tune(data, docs, data / "tuning", log=lambda *_: None)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["varied"] == "default" and len(rows) == 173
    assert "overall removal F1" in md.read_text() and "mean of per-category F1" in md.read_text()
    csv_path, md = tuning.ablate(data, docs, data / "ablation", log=lambda *_: None)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["run"] == "full" and float(rows[0]["dF1"]) == 0
    assert "| full |" in md.read_text()


def test_cutoffs_v1_row_equals_the_benchmark(dev):
    data, docs = dev
    apply.figures(data, "dev", docs, "01_raw_docling", data / "cv", data / "none.json", cv="company", log=lambda *_: None)
    v1 = tuning.cutoffs(data, data / "cv", docs, data / "cutoffs.csv", log=lambda *_: None)[0]
    overall = score_stage("cv", data / "cv", load_ground_truth(data / "03_manual_refined" / "annotations", docs)).overall
    assert (v1["tp"], v1["fp"], v1["fn"], v1["tn"]) == (overall.tp, overall.fp, overall.fn, overall.tn)
    with (data / "cutoffs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["cutoff"] for r in rows] == ["v1", *map(str, tuning.CUTOFF_GRID)]


def test_cutoffs_cli_reads_saved_predictions_only(dev, monkeypatch):
    from src.filtering.__main__ import main

    data, docs = dev
    (data / "splits.json").write_text(json.dumps({"dev": [], "test": docs[:1]}))
    stage = data / "stage"
    argv = ["x", "--data", str(data), "--splits", str(data / "splits.json"), "cutoffs", "--stage", "stage", "--split", "test"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="missing predictions file"):
        main()
    stage.mkdir()
    head = "doc,ref," + ",".join(f"p_{c}" for c in CATEGORIES)
    first = [f"{docs[0]},#/pictures/0,0.9,0,0,0", f"{docs[0]},#/pictures/1,0,0,0,0"]
    (stage / apply.PREDICTIONS_CSV).write_text("\n".join([head, *first]))
    with pytest.raises(SystemExit, match="no prediction for 1 reviewed pictures"):
        main()
    (stage / apply.PREDICTIONS_CSV).write_text("\n".join([head, *first, f"{docs[0]},#/pictures/2,0,0.97,0,0"]))
    main()
    with (stage / "cutoffs_test.csv").open() as f:
        v1 = next(csv.DictReader(f))
    assert [v1[k] for k in ("cutoff", "tp", "fp", "fn", "tn")] == ["v1", "1", "1", "0", "1"]
    assert [float(v1[k]) for k in ("recall", "fpr", "precision")] == [1.0, 0.5, 0.5]


@pytest.mark.parametrize("cmd", ["tune", "ablate"])
def test_cli_is_dev_only(cmd, tmp_path: Path, monkeypatch, capsys):
    from src.filtering.__main__ import main

    monkeypatch.setattr("sys.argv", ["x", "--data", str(tmp_path), cmd, "--split", "test"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and "invalid choice" in capsys.readouterr().err
