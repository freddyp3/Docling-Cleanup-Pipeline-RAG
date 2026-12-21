"""What the tiers of the cascade pass to each other."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.filtering.model import LABELS  # the four kinds of furniture, and "none" for a real figure


@dataclass(frozen=True)
class Question:
    """One picture that the logistic regression wasn't sure about. It never holds the name of the report."""

    ref: str
    page: int
    pages: int  # in the whole document
    image: bytes  # PNG
    caption: str
    box: tuple[float, float, float, float]  # left, top, right, bottom: fractions of the page, from its top left
    guess: str  # the logistic regression's top category
    guess_p: float


@dataclass(frozen=True)
class Answer:
    label: str  # one of LABELS
    confidence: float  # 0 to 1, as the model says it
    tier: str  # "vlm" or "frontier"
    model: str

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"unknown label: {self.label!r}")
        if not 0 <= self.confidence <= 1:  # also refuses nan
            raise ValueError(f"confidence not between 0 and 1: {self.confidence!r}")


class TierError(Exception):
    """A tier gave no usable answer (not running, timeout, refusal, nonsense). The cascade goes on without it."""


class Tier(Protocol):
    name: str
    model: str
    min_conf: float

    def ask(self, question: Question) -> Answer:
        """Raises TierError, and nothing else, if there is no usable answer."""


class AnswerStore(Protocol):
    """Remembers answers, so that a model is never asked (or paid) twice for the same picture, also after a crash."""

    def get(self, key: str) -> Answer | None: ...

    def put(self, key: str, answer: Answer) -> None: ...
