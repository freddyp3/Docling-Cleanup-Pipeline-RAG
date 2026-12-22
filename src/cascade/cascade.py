"""Asks one model after the other about what the logistic regressions of the three steps aren't sure about.

The first tier that is sure enough decides. If none is, or none answers, the result is as without a cascade: the picture
stays, it keeps its most likely caption, the tables stay apart. No failure removes a picture or stops a document. Every answer is remembered, so a repeated document costs no new calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from src.merging.features import DocIndex

from .pages import Pages, show
from .question import (
    CaptionIndex,
    Misconfigured,
    Unreachable,
    make_caption_question,
    make_prompt,
    make_question,
    make_table_question,
    same_text,
)
from .types import ON_PAGE, Answer, AnswerStore, AnyQuestion, CaptionQuestion, ReadQuestion, Tier, TierError

if TYPE_CHECKING:
    from src.config import Settings

# Where the cascade asks. Wider than what the logistic regression itself marks as unsure (pass_on), because many of its mistakes are
# a bit further out. Chosen on dev: docs/cascade_improvements.md
CAPTION_FROM, CAPTION_BELOW = 0.1, 0.8  # probability of the best block. Below: "no caption" is nearly always right, Claude would add one.
TABLE_FROM, TABLE_BELOW = 0.2, 0.9  # probability that it is one table
READ_MIN_CONF = 0.8  # for a caption read from the page: higher than for a choice, because it adds text to the document

GIVE_UP_AFTER = 3  # times in a row that a tier's server couldn't be reached
COUNTS = ("asked_vlm", "asked_frontier", "solved_vlm", "solved_frontier", "failed_vlm", "failed_frontier", "remembered")

log = logging.getLogger(__name__)


class Memory:
    """The AnswerStore for a single run: forgets everything at the end."""

    def __init__(self) -> None:
        self._answers: dict[str, Answer] = {}

    def get(self, key: str) -> Answer | None:
        return self._answers.get(key)

    def put(self, key: str, answer: Answer) -> None:
        self._answers[key] = answer


class Cascade:
    def __init__(self, tiers: list[Tier], answers: AnswerStore | None = None) -> None:
        """tiers: in the order in which they are asked. answers: None remembers in memory."""
        self.tiers = tiers
        self.answers = Memory() if answers is None else answers

    @classmethod
    def from_settings(cls, settings: Settings, answers: AnswerStore | None = None) -> Cascade:
        """Only the tiers that are switched on. The others aren't even imported, so their packages aren't needed."""
        tiers: list[Tier] = []
        if settings.vlm_enabled:
            from .vlm import VlmTier

            tiers.append(VlmTier(settings))
        if settings.frontier_enabled:
            from .frontier import FrontierTier

            tiers.append(FrontierTier(settings))
        return cls(tiers, answers)

    def start(self, pdf: Path | None = None) -> Run:
        """For one document: its three steps share the counts, and a tier that can't be reached is given up for all of them.
        pdf: for page images, if the JSON has none."""
        return Run(self, pdf)

    def resolve(self, doc: dict, predictions: list[dict]) -> tuple[list[dict], Counter]:
        """Only the pictures: Run.figures and its counts."""
        run = self.start()
        return run.figures(doc, predictions), run.counts


class Run:
    """The cascade on one document. counts has COUNTS, over all steps: "asked" are calls to a model (also failed ones),
    "remembered" are answers from the store, "solved" are cases that this tier decided, with a new or a remembered answer."""

    def __init__(self, cascade: Cascade, pdf: Path | None = None) -> None:
        self._pdf = pdf
        self.tiers, self.answers = cascade.tiers, cascade.answers
        self.counts = Counter(dict.fromkeys(COUNTS, 0))
        self._unreachable = Counter()  # per tier: times in a row. Only for this document, the next one tries again.

    def figures(self, doc: dict, predictions: list[dict]) -> list[dict]:
        """predictions from src.filtering.apply.predict, with the unsure ones decided where a tier is sure."""
        pictures = {p["self_ref"]: p for p in doc["pictures"] if p.get("content_layer") != "furniture"}
        out = []
        for prediction in predictions:
            picture = pictures.get(prediction["ref"])
            if prediction["rule"] == "pass_on" and picture is not None and (answer := self._decide(make_question(doc, picture, prediction))):
                if answer.label == "none":
                    prediction = {**prediction, "rule": "keep", "tier": answer.tier}
                else:
                    prediction = {**prediction, "rule": "remove", "top": answer.label, "p_top": answer.confidence, "tier": answer.tier}
            out.append(prediction)
        return out

    def captions(self, doc: dict) -> Callable[[dict, str, list[tuple[float, list[str]]]], list[str] | str | None]:
        """The second_opinion for src.captioning.model.correct on this document. A str is a caption read from the page."""
        index: CaptionIndex | None = None
        pages = Pages(doc, self._pdf)

        def second_opinion(picture: dict, decision: str, blocks: list[tuple[float, list[str]]]) -> list[str] | str | None:
            nonlocal index
            if decision != "pass_on" and not (blocks and CAPTION_FROM <= blocks[0][0] < CAPTION_BELOW):
                return None
            index = index or CaptionIndex(doc)  # only if there is a question
            question = make_caption_question(index, picture, blocks)
            if question is None:
                return None
            page = pages.get(question.page) if any(tier.reads_pages for tier in self.tiers) else None
            on_page = None if page is None else replace(question, image=show(page, question.box), on_page=True)
            answer = self._decide(question, "none" if decision == "none" else "1", on_page)
            if answer is None:
                return None
            if answer.label == ON_PAGE:
                return self._confirm(question, answer, show(page, question.box, close_up=True))
            return [] if answer.label == "none" else list(question.candidates[int(answer.label) - 1].refs)

        return second_opinion

    def _confirm(self, question: CaptionQuestion, first: Answer, close_up: bytes) -> list[str] | str | None:
        """The caption that was read from the page. It has to be read twice, the second time from another image and without the
        first answer, and both have to be the same. Otherwise None: the result is as without a cascade."""
        for candidate in question.candidates:  # Docling did read it
            if same_text(candidate.text, first.text):
                return list(candidate.refs)
        if first.confidence < READ_MIN_CONF:
            return None
        tier = next(tier for tier in self.tiers if tier.name == first.tier)
        second = self._answer(tier, ReadQuestion(question.ref, question.page, close_up))
        agree = second is not None and second.confidence >= READ_MIN_CONF and same_text(first.text, second.text)
        return second.text if agree else None

    def tables(self, doc: dict) -> Callable[[dict], bool | None]:
        """The second_opinion for src.merging.apply.merge_doc on this document."""
        index: DocIndex | None = None

        def second_opinion(pair: dict) -> bool | None:
            nonlocal index
            if pair["decision"] != "pass_on" and not TABLE_FROM <= pair["p_merge"] < TABLE_BELOW:
                return None
            index = index or DocIndex(doc)  # only if there is a question
            answer = self._decide(make_table_question(index, pair), "same" if pair["decision"] == "merge" else "different")
            return None if answer is None else answer.label == "same"

        return second_opinion

    def _decide(self, question: AnyQuestion | None, guess: str | None = None, on_page: CaptionQuestion | None = None) -> Answer | None:
        """The answer of the first tier that is sure enough. None: nobody is, or there is nothing to show them.
        guess: the logistic regression's own answer. A tier that only confirms has to say the same, otherwise the next one is asked.
        Pictures have none: there the unsure logistic regression leans to a kind of furniture but keeps the picture.
        on_page: the same question with the whole page, for the tiers that may read a caption from it."""
        if question is None:
            return None
        for tier in self.tiers:
            answer = self._answer(tier, on_page if on_page is not None and tier.reads_pages else question)
            if answer is not None and answer.confidence >= tier.min_conf and (guess in (None, answer.label) or not tier.only_confirms):
                self.counts[f"solved_{tier.name}"] += 1
                return answer
        return None

    def _answer(self, tier: Tier, question: AnyQuestion) -> Answer | None:
        counts, unreachable = self.counts, self._unreachable
        key = answer_key(tier, question)
        if (answer := self.answers.get(key)) is not None:  # before the next check: it counts even if the server is dead
            counts["remembered"] += 1
            return answer
        if unreachable[tier.name] >= GIVE_UP_AFTER:
            return None
        counts[f"asked_{tier.name}"] += 1
        try:
            answer = tier.ask(question)
            if answer.label not in make_prompt(question).labels:
                raise TierError("the answer is no label of this question")
        except TierError as error:
            counts[f"failed_{tier.name}"] += 1
            log.warning("%s gave no answer for %s: %s", tier.name, question.ref, error)
            if isinstance(error, Misconfigured):
                unreachable[tier.name] = GIVE_UP_AFTER
            else:  # any other failure is an answer from the server, so it ends the row
                unreachable[tier.name] = unreachable[tier.name] + 1 if isinstance(error, Unreachable) else 0
            if unreachable[tier.name] >= GIVE_UP_AFTER:
                log.warning("%s is not asked again for this document", tier.name)
            return None
        unreachable[tier.name] = 0
        self.answers.put(key, answer)
        return answer


def answer_key(tier: Tier, question: AnyQuestion) -> str:
    """Changes with everything that can change the answer: the model, the prompt, the image, and the text next to it.

    Not with min_conf: the threshold is applied to the remembered answer, so changing it costs no new calls.
    """
    prompt = make_prompt(question)
    text = json.dumps([tier.name, tier.model, prompt.system, prompt.schema, prompt.text])
    return hashlib.sha256(text.encode() + b"\0" + (question.image or b"")).hexdigest()
