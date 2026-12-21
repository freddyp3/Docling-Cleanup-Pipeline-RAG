"""Asks one model after the other about the pictures that the logistic regression isn't sure about (rule pass_on).

The first tier that is sure enough decides. If none is, or none answers, the picture stays: no failure removes a picture or
stops a document. Every answer is remembered, so a repeated document costs no new calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from typing import TYPE_CHECKING

from .question import SCHEMA, SYSTEM, Misconfigured, Unreachable, make_question, render
from .types import Answer, AnswerStore, Question, Tier, TierError

if TYPE_CHECKING:
    from src.config import Settings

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

    def resolve(self, doc: dict, predictions: list[dict]) -> tuple[list[dict], Counter]:
        """predictions from src.filtering.apply.predict, with the unsure ones decided where a tier is sure, and COUNTS.

        "asked" are calls to a model (also failed ones), "remembered" are answers from the store, "solved" are pictures that
        this tier decided, with a new or a remembered answer.
        """
        counts = Counter(dict.fromkeys(COUNTS, 0))
        unreachable = Counter()  # per tier: times in a row. Only for this document, the next one tries again.
        pictures = {p["self_ref"]: p for p in doc["pictures"] if p.get("content_layer") != "furniture"}
        out = []
        for prediction in predictions:
            picture = pictures.get(prediction["ref"])
            if prediction["rule"] == "pass_on" and picture is not None and (question := make_question(doc, picture, prediction)):
                prediction = self._decide(question, prediction, counts, unreachable)
            out.append(prediction)
        return out, counts

    def _decide(self, question: Question, prediction: dict, counts: Counter, unreachable: Counter) -> dict:
        for tier in self.tiers:
            answer = self._answer(tier, question, counts, unreachable)
            if answer is None or answer.confidence < tier.min_conf:
                continue
            counts[f"solved_{tier.name}"] += 1
            if answer.label == "none":
                return {**prediction, "rule": "keep", "tier": tier.name}
            return {**prediction, "rule": "remove", "top": answer.label, "p_top": answer.confidence, "tier": tier.name}
        return prediction

    def _answer(self, tier: Tier, question: Question, counts: Counter, unreachable: Counter) -> Answer | None:
        key = answer_key(tier, question)
        if (answer := self.answers.get(key)) is not None:  # before the next check: it counts even if the server is dead
            counts["remembered"] += 1
            return answer
        if unreachable[tier.name] >= GIVE_UP_AFTER:
            return None
        counts[f"asked_{tier.name}"] += 1
        try:
            answer = tier.ask(question)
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


def answer_key(tier: Tier, question: Question) -> str:
    """Changes with everything that can change the answer: the model, the prompt, the image, and what render() says about it.

    Not with min_conf: the threshold is applied to the remembered answer, so changing it costs no new calls.
    """
    text = json.dumps([tier.name, tier.model, SYSTEM, SCHEMA, render(question)])
    return hashlib.sha256(text.encode() + b"\0" + question.image).hexdigest()
