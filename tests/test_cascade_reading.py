"""Captions that Docling didn't read: only the frontier model may read one from the page, and only if it reads the same twice."""

from __future__ import annotations

import base64
import io
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from src.captioning.assign import Box, tree_problems
from src.captioning.pdf_text import Line, PdfPage
from src.cascade import pages
from src.cascade.cascade import Cascade, Memory
from src.cascade.frontier import FrontierTier
from src.cascade.pages import Pages, show
from src.cascade.question import make_prompt, parse_reading, same_text
from src.cascade.types import Answer, CaptionQuestion, ReadQuestion, TierError
from src.cascade.vlm import VlmTier
from src.config import Settings
from src.pipeline import __main__ as cli
from src.pipeline import steps
from src.pipeline.__main__ import report as printed
from src.pipeline.steps import Models, clean
from src.storage.store import PostgresAnswers, Store
from tests.test_cascade import FakeTier, all_unsure, fake_server
from tests.test_cascade_frontier import KEY, body, message, replies
from tests.test_pipeline import report

pytest_plugins = "tests.services"

MAP = "#/pictures/6"
READ = "Figure 7-1: Geology of the north zone"
PLAIN = [{"$ref": "#/texts/0"}]


def png(size=(612, 792), color="white") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def with_pages(doc: dict | None = None) -> dict:
    doc = doc or report()
    for page in doc["pages"].values():
        page["image"] = {"uri": "data:image/png;base64," + base64.b64encode(png()).decode()}
    return doc


class Reader(FakeTier):
    """A frontier model. first, second: (label, confidence, text) of the two readings, or an exception."""

    def __init__(self, first, second=("none", 0.9, ""), name="frontier"):
        super().__init__(name=name, min_conf=0.5)
        self.first, self.second = first, second

    def ask(self, question):
        self.questions.append(question)
        reply = self.second if isinstance(question, ReadQuestion) else self.first
        if isinstance(reply, Exception):
            raise reply
        label, confidence, text = reply
        return Answer(label, confidence, self.name, self.model, text)


@pytest.fixture(scope="module")
def unsure() -> Models:
    trained = Models.load()
    return replace(trained, captions=all_unsure(trained).captions)


def run(models, *tiers, doc=None, answers=None, pdf=None):
    out, summary = clean(doc or with_pages(), models, Cascade(list(tiers), answers), pdf)
    assert tree_problems(out) == []
    return out, summary


def caption(doc: dict) -> list[dict]:
    return next(p for p in doc["pictures"] if p["self_ref"] == MAP)["captions"]


# ---------- the caption that is added ----------


def test_a_caption_that_is_read_twice_is_added(unsure):
    before = with_pages()
    tier = Reader(("on_page", 0.9, READ), ("read", 0.9, READ))
    out, summary = run(unsure, tier, doc=before)
    [link] = caption(out)
    new = out["texts"][-1]
    assert link == {"$ref": new["self_ref"]} and len(out["texts"]) == len(before["texts"]) + 1 == 5
    assert (new["text"], new["orig"], new["label"], new["parent"]) == (READ, "", "caption", {"$ref": MAP})  # orig: Docling read nothing
    assert new["prov"][0]["page_no"] == 3
    assert summary["read_captions"] == [3] and "please check: 1 (page 3)" in printed(summary)
    assert [type(q) for q in tier.questions] == [CaptionQuestion, ReadQuestion]
    assert len(before["texts"]) == 4  # the input is left alone


def test_the_second_reading_does_not_know_the_first(unsure):
    tier = Reader(("on_page", 0.9, READ), ("read", 0.9, READ))
    run(unsure, tier)
    first, second = tier.questions
    prompt = make_prompt(second)
    assert "Geology" not in prompt.text + prompt.system and first.image != second.image


@pytest.mark.parametrize(
    "first, second",
    [
        (("on_page", 0.9, READ), ("read", 0.9, "Figure 7-1: Geology of the south zone")),  # another word
        (("on_page", 0.9, READ), ("read", 0.9, "Figure 7-7: Geology of the north zone")),  # another number
        (("on_page", 0.9, READ), ("read", 0.9, READ + " (2024)")),  # more text
        (("on_page", 0.9, READ), ("none", 0.9, "")),
        (("on_page", 0.9, READ), ("read", 0.79, READ)),
        (("on_page", 0.79, READ), ("read", 0.9, READ)),
        (("on_page", 0.9, READ), TierError("nonsense")),
        (TierError("nonsense"), ("read", 0.9, READ)),
    ],
)
def test_any_doubt_leaves_everything_as_without_a_cascade(unsure, first, second):
    out, summary = run(unsure, Reader(first, second))
    assert out == clean(with_pages(), unsure)[0] and caption(out) == PLAIN and summary["read_captions"] == []


def pdf_with(monkeypatch, *lines: tuple[str, float]) -> Path:
    """A PDF with these lines on page 3: (text, top)"""
    pages = [PdfPage(612, 792) for _ in range(6)]
    pages[2].lines = [Line(text, Box(150, top, 450, top - 10)) for text, top in lines]
    monkeypatch.setattr(steps, "read_pages", lambda path: pages)
    return Path("report.pdf")


def test_claude_reads_a_caption_and_one_from_the_pdf_is_left_over(unsure, monkeypatch):
    """The one from the PDF had the number before it. It goes, and the numbers have no gap."""
    pdf = pdf_with(monkeypatch, ("Figure 9: Of nothing", 60))
    tier = Reader(("on_page", 0.9, READ), ("read", 0.9, READ))
    out, summary = run(unsure, tier, pdf=pdf)
    assert "Figure 9: Of nothing" in [c.text for c in tier.questions[0].candidates]  # Claude could have taken it
    without, _ = run(unsure, Reader(("on_page", 0.9, READ), ("read", 0.9, READ)))
    assert out == without and out["texts"][4]["text"] == READ and out["texts"][4]["self_ref"] == "#/texts/4"
    assert summary["read_captions"] == [3] and summary["pdf_captions"] == []


def test_claude_reads_a_caption_that_the_pdf_has_too(unsure, monkeypatch):
    """The text of the PDF is taken, with its own place on the page. It is there once."""
    pdf = pdf_with(monkeypatch, (READ, 60), ("Figure 9: Of nothing", 80))
    out, summary = run(unsure, Reader(("on_page", 0.9, READ), ("read", 0.9, READ)), pdf=pdf)
    assert [t["text"] for t in out["texts"][4:]] == [READ] and caption(out) == [{"$ref": "#/texts/4"}]
    assert out["texts"][4]["prov"][0]["bbox"]["t"] == 60
    assert summary["read_captions"] == [] and summary["pdf_captions"] == [3]


def test_a_caption_that_docling_did_read_is_linked_not_added(unsure):
    tier = Reader(("on_page", 0.9, "FIGURE 2 - a drawing that Docling didn’t find"))
    out, summary = run(unsure, tier)
    assert caption(out) == [{"$ref": "#/texts/3"}] and len(out["texts"]) == 4 and summary["read_captions"] == []
    assert len(tier.questions) == 1


def test_two_figures_with_the_same_caption_share_the_block(unsure):
    from src.captioning.model import add_caption

    doc = report()
    once, ref = add_caption(doc, doc["pictures"][6], READ)
    twice, same = add_caption(once, doc["pictures"][2], READ)
    other, new = add_caption(twice, doc["pictures"][3], READ)  # on another page
    assert ref == same and twice is once and new != ref and len(other["texts"]) == len(doc["texts"]) + 2


# ---------- who may read ----------


def test_the_local_model_never_sees_the_page(unsure):
    vlm = Reader(("on_page", 1, READ), ("read", 1, READ), name="vlm")
    out, summary = run(unsure, vlm)
    [question] = vlm.questions
    assert not question.on_page and "on_page" not in make_prompt(question).labels
    assert caption(out) == PLAIN and summary["read_captions"] == [] and summary["failed_vlm"] == 1
    assert VlmTier.reads_pages is False and FrontierTier.reads_pages is True


def test_with_both_only_the_frontier_model_reads(unsure):
    vlm, frontier = FakeTier(("none", 0.1)), Reader(("on_page", 0.9, READ), ("read", 0.9, READ))
    _, summary = run(unsure, vlm, frontier)
    assert [q.on_page for q in vlm.questions] == [False] and frontier.questions[0].on_page and summary["read_captions"] == [3]


def test_without_a_page_image_nothing_can_be_read(unsure):
    tier = Reader(("on_page", 0.9, READ), ("read", 0.9, READ))
    out, _ = run(unsure, tier, doc=report())
    assert len(tier.questions) == 1 and not tier.questions[0].on_page and caption(out) == PLAIN


def test_only_captions_are_read():
    tier = Reader(("none", 0.9, ""))
    run(all_unsure(Models.load()), tier)
    for question in tier.questions:
        assert ("on_page" in make_prompt(question).labels) == isinstance(question, CaptionQuestion)


# ---------- answers ----------


@pytest.mark.parametrize("answer", [
    {"label": "on_page", "confidence": 0.9}, {"label": "on_page", "text": " \n", "confidence": 0.9}, {"label": "on_page", "text": 5, "confidence": 0.9},
    {"label": "on_page", "text": "x" * 601, "confidence": 0.9}, {"label": "on_page", "text": "x", "confidence": 2}, {"label": "3", "text": "", "confidence": 1}, [],
])  # fmt: skip
def test_broken_readings_are_no_answer(answer):
    with pytest.raises(TierError):
        parse_reading(json.dumps(answer), ("1", "none", "on_page"))


def test_a_reading_is_one_line_and_only_counts_for_its_label():
    assert parse_reading('{"label": "on_page", "text": " Figure 1:\\n Map\\u0000 ", "confidence": 0.9}', ("1", "on_page")) == ("on_page", 0.9, "Figure 1: Map")
    assert parse_reading('{"label": "1", "text": "ignored", "confidence": 0.9}', ("1", "on_page")) == ("1", 0.9, "")


@pytest.mark.parametrize("a, b, same", [
    ("Figure 7–1:  Map", "FIGURE 7-1 Map.", True), ("Figure 7-1", "Figure 7-2", False), ("...", "—", False), ("", "", False), ("Zone A", "Zone B", False),
])  # fmt: skip
def test_same_text(a, b, same):
    assert same_text(a, b) is same


def test_the_answers_are_remembered_with_their_text(unsure, database_url):
    with Store(database_url) as store:
        store.init()
        store.init()  # adds the column to an older database, and can be repeated
    for answers in (Memory(), PostgresAnswers(database_url)):
        tier = Reader(("on_page", 0.9, READ), ("read", 0.9, READ))
        first, _ = run(unsure, tier, answers=answers)
        second, summary = run(unsure, tier, answers=answers)
        assert first == second and len(tier.questions) == 2 and summary["remembered"] == 2 and summary["read_captions"] == [3]
    answers.close()


# ---------- page images ----------


def test_page_images_come_from_the_json_or_the_pdf(monkeypatch, tmp_path):
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, png((100, 200)))

    monkeypatch.setattr(pages.subprocess, "run", fake)
    assert Pages(with_pages(), tmp_path / "x.pdf").get(3).size == (612, 792) and calls == []
    from_pdf = Pages(report(), tmp_path / "x.pdf")
    assert from_pdf.get(3).size == (100, 200) and from_pdf.get(3) and len(calls) == 1 and calls[0][1:5] == ["-f", "3", "-l", "3"]
    assert Pages(report()).get(3) is None


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.CalledProcessError(1, "x"), subprocess.TimeoutExpired("x", 1)])
def test_a_page_that_cannot_be_rendered_is_only_a_warning(monkeypatch, caplog, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(pages.subprocess, "run", fail)
    assert Pages(report(), Path("Secret Mining Corp.pdf")).get(3) is None
    assert "no image of page 3" in caplog.text and "Secret" not in caplog.text


def test_the_figure_is_outlined_and_the_close_up_is_smaller():
    page = Image.new("RGB", (1000, 1000), "white")
    whole, close = (Image.open(io.BytesIO(show(page, (0.4, 0.4, 0.6, 0.6), c))) for c in (False, True))
    assert whole.size == (1000, 1000) and close.width == close.height == pytest.approx(444, abs=3)
    assert whole.getpixel((500, 399)) == (255, 0, 0) and whole.getpixel((500, 500)) == (255, 255, 255)
    assert page.getpixel((500, 399)) == (255, 255, 255)  # the page itself is left alone
    assert Image.open(io.BytesIO(show(page, (-0.1, 0, 1.1, 1), True))).size == (1000, 1000)  # a figure as large as the page


# ---------- through the API client, and the command line ----------


def test_the_frontier_tier_reads_a_caption(unsure, monkeypatch):
    first, second = ({"label": label, "text": READ, "confidence": 0.9} for label in ("on_page", "read"))
    with fake_server(replies(*((200, body(message(text=json.dumps(a)))) for a in (first, second)))) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        out, summary = run(unsure, FrontierTier(Settings(frontier_enabled=True, anthropic_api_key=KEY)))
    assert out["texts"][-1]["text"] == READ and summary["read_captions"] == [3] and len(server.requests) == 2
    schemas = [r.body["output_config"]["format"]["schema"] for r in server.requests]
    assert all(s["required"] == ["label", "text", "confidence"] for s in schemas) and schemas[1]["properties"]["label"]["enum"] == ["read", "none"]


@pytest.mark.parametrize("args", [["--split", "dev", "--pdf", "x.pdf"], ["--file", "report.json", "--pdf", "missing.pdf"]])
def test_pdf_needs_a_file(args, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["pipeline", *args])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--pdf needs" in (err := capsys.readouterr().err) or "file not found" in err
