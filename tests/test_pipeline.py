"""End-to-end pipeline on one hand-made report of 6 pages, with the trained models from models/.

Every page has the same logo at the top. Pages 1 and 2: the table of contents. Page 3: a map, but Docling linked its caption
to the logo. Pages 4 and 5: a table that continues on the next page. Page 6: another table.
"""

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from src.benchmark.combined import STAGES
from src.captioning.assign import Box, tree_problems
from src.captioning.pdf_text import Line, PdfPage
from src.merging import __main__ as merging_cli
from src.merging import model as merging
from src.pipeline import __main__ as cli
from src.pipeline import steps
from src.pipeline.steps import Models, clean
from tests.test_captioning import make_doc
from tests.test_filtering_features import png_uri
from tests.test_merging import data as table_data

REPO = Path(__file__).resolve().parents[1]
LOGO, MAP = (40, 770, 120, 745), (100, 650, 500, 350)
TOP, BOTTOM = (60, 720, 550, 500), (60, 400, 550, 70)
CONTENTS = [["1 Summary", "6"], ["2 Geology", "9"]]
HOLES = [["Hole", "From", "To"], ["DH-1", "0", "5"], ["DH-2", "5", "9"]]
MORE_HOLES = [["Hole", "From", "To"], ["DH-3", "9", "12"]]
ASSAYS = [["Sample", "Au", "Ag", "Cu"], ["S1", "1", "2", "3"]]
ORDER = ["pictures/0", "tables/0", "pictures/1", "tables/1", "pictures/2", "pictures/6", "texts/3", "pictures/3", "tables/2",
         "pictures/4", "tables/3", "pictures/5", "tables/4"]  # fmt: skip


def report(caption="Figure 1: Property map") -> dict:
    doc = make_doc(
        pictures=[*((page, LOGO, [0] if page == 3 else []) for page in range(1, 7)), (3, MAP, [])],
        texts=[
            (3, (150, 340, 450, 330), "caption", caption),
            (4, (60, 415, 300, 405), "caption", "Table 1: Drill holes"),
            (6, (60, 735, 300, 725), "caption", "Table 2: Assays"),
            (3, (150, 110, 450, 100), "caption", "Figure 2: A drawing that Docling didn't find"),
        ],
        tables=[(1, BOTTOM, []), (2, TOP, []), (4, BOTTOM, [1]), (5, TOP, []), (6, TOP, [2])],
        pages=range(1, 7),
    )
    doc["body"]["children"] = [{"$ref": f"#/{ref}"} for ref in ORDER]
    for p in doc["pictures"]:
        p.update(image={"uri": png_uri(0.8 if p["self_ref"] == "#/pictures/6" else 0.3)}, annotations=[])
    for t, rows in zip(doc["tables"], [CONTENTS, CONTENTS, HOLES, MORE_HOLES, ASSAYS]):
        t.update(data=table_data(rows), annotations=[], label="document_index" if rows is CONTENTS else "table")
    return doc


def linked_report(caption="Figure 1: Property map") -> dict:
    """The caption is already linked to the map, so the logistic regression is sure about it and no cascade is asked."""
    doc = report(caption)
    logo, picture = doc["pictures"][2], doc["pictures"][6]
    logo["captions"], picture["captions"] = [], [{"$ref": "#/texts/0"}]
    for p in (logo, picture):
        p["children"] = list(p["captions"])
    doc["texts"][0]["parent"] = {"$ref": picture["self_ref"]}
    return doc


@pytest.fixture(scope="module")
def models() -> Models:
    return Models.load()


def rows(table: dict) -> list[str]:
    return [r[0]["text"] for r in table["data"]["grid"]]


# ---------- the three steps ----------


def test_the_three_steps(models):
    doc = report()
    before = copy.deepcopy(doc)
    out, summary = clean(doc, models)
    assert doc == before  # the input is left alone
    # 1. every logo is furniture, the map stays
    assert [p["content_layer"] for p in out["pictures"]] == ["furniture"] * 6 + ["body"]
    # 2. the caption goes from the logo to the map
    assert [p["captions"] for p in out["pictures"]] == [[]] * 6 + [[{"$ref": "#/texts/0"}]]
    # 3. the drill hole table is one table, without the repeated header; the table of contents and the assays are left alone
    assert [[p["page_no"] for p in t["prov"]] for t in out["tables"]] == [[1], [2], [4, 5], [6]]
    assert rows(out["tables"][2]) == ["Hole", "DH-1", "DH-2", "DH-3"]
    assert summary == {
        "pages": 6, "pictures": 7, "removed_header_footer": 6, "removed_logo": 0, "removed_other": 0, "removed_decorative": 0,
        "unsure_pictures": [], "captions_changed": 1, "unsure_captions": [], "tables": 5, "tables_after": 4,
        "pieces_joined": 2, "joined_tables": 1, "unsure_tables": [], "uneven_tables": [],
    }


def test_nothing_is_lost(models):
    doc = report()
    out, _ = clean(doc, models)
    without_parent = lambda texts: [{k: v for k, v in t.items() if k != "parent"} for t in texts]
    assert without_parent(out["texts"]) == without_parent(doc["texts"])
    assert [(p["self_ref"], p["image"]) for p in out["pictures"]] == [(p["self_ref"], p["image"]) for p in doc["pictures"]]
    assert sum(len(rows(t)) for t in out["tables"]) == sum(len(rows(t)) for t in doc["tables"]) - 1  # the repeated header
    assert tree_problems(out) == []


def test_caption_text_of_a_removed_picture_is_moved_out_of_it(models):
    """docling-core prints no text that is inside a removed picture, so it would be missing from the Markdown."""
    doc = report("Head office: Toronto")
    doc["pictures"].pop()  # no map on the page, so no other picture can take the text
    doc["body"]["children"].remove({"$ref": "#/pictures/6"})
    out, _ = clean(doc, models)
    logo, text = out["pictures"][2], out["texts"][0]
    assert (logo["content_layer"], logo["captions"], logo["children"]) == ("furniture", [], [])
    assert text["parent"] == {"$ref": "#/body"}
    order = [c["$ref"] for c in out["body"]["children"]]
    assert order.index("#/texts/0") == order.index("#/pictures/2") + 1


def test_notes_only_on_removed_pictures(models):
    """docling-core prints notes as text ("Pass on"), except those of removed pictures."""
    out, _ = clean(report(), models)
    noted = [x for x in (*out["pictures"], *out["tables"]) if x["annotations"]]
    assert len(noted) == 6 and all(x["content_layer"] == "furniture" for x in noted)


def test_unsure_cases_are_in_the_summary_not_in_the_document(models):
    never = {c: 1.1 for c in models.figures.min_conf}
    unsure = Models(
        replace(models.figures, min_conf=never, keep_below=0.0),
        replace(models.captions, unsure=1.1),
        replace(models.tables, thresholds={"merge_min": 1.1, "keep_below": 0.0}),
    )
    out, summary = clean(report(), unsure)
    assert summary["unsure_pictures"] == [1, 2, 3, 4, 5, 6, 3]
    assert summary["unsure_captions"] == [3] and summary["unsure_tables"] == [4, 5]
    assert not any(x["annotations"] for x in (*out["pictures"], *out["tables"])) and len(out["tables"]) == 5
    assert "not sure, so kept: 7 (page 1, 2, 3, 4, 5, 6)" in cli.report(summary)


def test_second_run_changes_nothing(models):
    once, _ = clean(report(), models)
    twice, summary = clean(once, models)
    assert twice == once
    assert not any(v for k, v in summary.items() if k not in ("pages", "pictures", "tables", "tables_after"))


def test_document_without_pictures_tables_or_pages(models):
    doc = {**make_doc([], []), "pages": {}}
    assert clean(doc, models)[0] == doc


# ---------- with the PDF ----------


CUT, WHOLE = "Figure 1: Property", "Figure 1: Property map of the northern claims"


@pytest.fixture
def pdf(monkeypatch, tmp_path) -> Path:
    """A PDF whose page 3 holds the whole caption of the map, and a caption that fits no picture."""
    pages = [PdfPage(612, 792) for _ in range(6)]
    pages[2].lines = [Line("Figure 9: Of nothing", Box(150, 60, 300, 50)), Line(WHOLE, Box(150, 340, 450, 330))]
    monkeypatch.setattr(steps, "read_pages", lambda path: pages if path.name == "report.pdf" else [])
    (tmp_path / "report.pdf").write_bytes(b"")
    return tmp_path / "report.pdf"


def test_a_cut_off_caption_comes_from_the_pdf(models, pdf):
    doc = report(CUT)
    before = copy.deepcopy(doc)
    out, summary = clean(doc, models, pdf=pdf)
    n = len(doc["texts"])
    assert doc == before and tree_problems(out) == []
    assert [t["text"] for t in out["texts"]] == [*(t["text"] for t in doc["texts"]), WHOLE]  # Docling's texts all stay, the unused one is gone
    assert out["pictures"][6]["captions"] == [{"$ref": f"#/texts/{n}"}] and out["texts"][n]["parent"] == {"$ref": "#/pictures/6"}
    assert summary["pdf_captions"] == [3] and "from the PDF, because Docling didn't read them well: 1 (page 3)" in cli.report(summary)
    # everything else is as without the PDF
    plain, plain_summary = clean(doc, models)
    assert out["tables"] == plain["tables"] and [p["content_layer"] for p in out["pictures"]] == [p["content_layer"] for p in plain["pictures"]]
    assert {k: v for k, v in summary.items() if k != "pdf_captions"} == plain_summary


def test_the_pdf_changes_nothing_if_docling_read_the_caption(models, pdf):
    out, summary = clean(report(WHOLE), models, pdf=pdf)
    assert out == clean(report(WHOLE), models)[0] and summary["pdf_captions"] == []


def test_a_second_run_with_the_pdf_changes_nothing(models, pdf):
    once, _ = clean(report(CUT), models, pdf=pdf)
    assert clean(once, models, pdf=pdf)[0] == once


def test_a_pdf_that_cannot_be_read_is_as_none(models, pdf):
    other = pdf.with_name("other.pdf")
    assert clean(report(CUT), models, pdf=other) == clean(report(CUT), models)


# ---------- command line ----------


def run(monkeypatch, *args) -> None:
    monkeypatch.setattr(sys, "argv", ["pipeline", *map(str, args)])
    cli.main()


@pytest.fixture
def file(tmp_path: Path) -> Path:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report(), indent=2))
    return path


def test_one_file(file, monkeypatch, capsys):
    run(monkeypatch, "--file", file)
    out = file.with_name("report_clean.json")
    assert json.loads(out.read_text()) == clean(report(), Models.load())[0]
    printed = capsys.readouterr().out
    assert "6 of 7 removed: 6 page headers / footers" in printed and "2 pieces joined into 1" in printed and str(out) in printed
    first = out.read_bytes()
    run(monkeypatch, "--file", file, "--out", out)
    assert out.read_bytes() == first


def test_one_file_with_its_pdf(file, pdf, monkeypatch, capsys):
    file.write_text(json.dumps(report(CUT)))
    run(monkeypatch, "--file", file, "--pdf", pdf)
    out = json.loads(file.with_name("report_clean.json").read_text())
    assert out == clean(report(CUT), Models.load(), pdf=pdf)[0] and out["texts"][-1]["text"] == WHOLE
    assert "didn't read them well: 1 (page 3)" in capsys.readouterr().out


@pytest.mark.parametrize("content, message", [
    (None, "file not found"), (b"%PDF-1.7 \xff\xfe", "not a JSON file"),
    (b"[1, 2]", "not a DoclingDocument"), (b'{"pictures": []}', "not a DoclingDocument"),
])  # fmt: skip
def test_wrong_input_is_a_clear_message(tmp_path, monkeypatch, content, message):
    path = tmp_path / "input.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, "--file", path)
    assert not (tmp_path / "input_clean.json").exists()


def test_says_so_when_the_pictures_are_not_in_the_json(tmp_path, monkeypatch, capsys):
    doc = report()
    for p in doc["pictures"]:
        p["image"] = None
    (tmp_path / "report.json").write_text(json.dumps(doc))
    run(monkeypatch, "--file", tmp_path / "report.json")
    assert "7 pictures have no image" in capsys.readouterr().out


def test_input_is_never_overwritten(file, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--file", file, "--out", file)
    assert "would overwrite the input" in capsys.readouterr().err


def test_missing_model_is_named(tmp_path):
    with pytest.raises(SystemExit, match="filter_v1.json.*caption_v2.json.*merge_v1.json"):
        Models.load(tmp_path)


def test_reads_only_the_file_and_the_models(file):
    """Nothing from the data folder is opened (the labels are in there)."""
    code = (
        "import sys\n"
        "def hook(event, args):\n"
        "    if event == 'open' and 'benchmark_data' in str(args[0]): raise RuntimeError(f'opened {args[0]}')\n"
        "sys.addaudithook(hook)\n"
        "from src.pipeline.__main__ import main\n"
        "main()\n"
    )
    res = subprocess.run([sys.executable, "-c", code, "--file", str(file)], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# ---------- benchmark documents ----------

DOCS = ["001_A_x", "001_A_y", "002_B_x", "003_C_x", "004_D_x"]  # 001 and 002 filed the same report


@pytest.fixture
def benchmark(tmp_path: Path) -> Path:
    labels = {"#/pictures/6": {"furniture": "none", "fixed": True, "captions": ["#/texts/0"]}}
    labels.update({f"#/pictures/{i}": {"furniture": "header_footer"} for i in range(6)})
    pairs = [{"a": "#/tables/2", "b": "#/tables/3", "merge": True}, {"a": "#/tables/3", "b": "#/tables/4", "merge": False}]
    for d in DOCS:
        doc = {**report("Figure 1: " + ("Same map" if d in ("001_A_x", "002_B_x") else d)), "name": d}
        for folder, content in (("01_raw_docling", doc), ("02_post_processed", doc),
                                ("03_manual_refined/annotations", {"pictures": labels}), ("03_manual_refined/tables", {"pairs": pairs})):
            (tmp_path / folder).mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / f"{d}.json").write_text(json.dumps(content))
    return tmp_path


def split_run(data: Path, split: str, monkeypatch) -> dict[str, Models]:
    """{document: the models it was cleaned with}"""
    (data / "splits.json").write_text(json.dumps({"dev": [], "test": [], split: DOCS}))
    used = {}
    monkeypatch.setattr(cli, "clean", lambda doc, models: used.update({doc["name"]: models}) or clean(doc, models))
    run(monkeypatch, "--split", split, "--data", data, "--splits", data / "splits.json")
    assert sorted(p.stem for p in (data / "07_pipeline").glob("*.json")) == DOCS
    return used


def test_dev_documents_get_models_that_never_saw_their_company(benchmark, monkeypatch):
    used = split_run(benchmark, "dev", monkeypatch)
    for doc, models in used.items():
        same_group = {"001", "002"} if doc[:3] in ("001", "002") else {doc[:3]}
        others = [d for d in DOCS if d[:3] not in same_group]
        assert models.figures.training_docs == models.captions.training_docs == models.tables.training_docs == others


def test_test_documents_get_the_trained_models(benchmark, monkeypatch):
    monkeypatch.setattr(cli, "company_models", lambda *a: pytest.fail("trained on test"))
    used = split_run(benchmark, "test", monkeypatch)
    assert all(m == Models.load() for m in used.values())


def test_split_with_a_pdf_for_only_some_documents(benchmark, monkeypatch, capsys):
    (benchmark / "00_source_pdfs").mkdir()
    (benchmark / "00_source_pdfs" / f"{DOCS[2]}.pdf").write_bytes(b"")
    pages = [PdfPage(612, 792) for _ in range(6)]
    pages[2].lines = [Line("Figure 1: Same map of the whole northern area", Box(150, 340, 450, 330))]
    monkeypatch.setattr(steps, "read_pages", lambda path: pages)
    (benchmark / "splits.json").write_text(json.dumps({"dev": [], "test": DOCS}))
    run(monkeypatch, "--split", "test", "--data", benchmark, "--splits", benchmark / "splits.json")
    assert "didn't read them well: 1\n" in capsys.readouterr().out.split("All 5 documents")[1]


def test_training_on_another_data_folder_does_not_touch_the_trained_model(benchmark, monkeypatch):
    (benchmark / "splits.json").write_text(json.dumps({"dev": DOCS, "test": []}))
    real = (REPO / "models" / "merge_v1.json").read_bytes()
    monkeypatch.setattr(sys, "argv", ["merging", "--data", str(benchmark), "--splits", str(benchmark / "splits.json"), "train"])
    merging_cli.main()
    assert Models.load().tables.training_docs != merging.Model.load(benchmark / "models" / "merge_v1.json").training_docs == DOCS
    assert (REPO / "models" / "merge_v1.json").read_bytes() == real


def test_the_benchmark_scores_the_pipeline_on_every_method():
    assert all("07_pipeline" in stages for split in STAGES.values() for stages in split.values())
