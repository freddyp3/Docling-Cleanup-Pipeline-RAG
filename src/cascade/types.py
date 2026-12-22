"""What the tiers of the cascade pass to each other."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.filtering.model import LABELS  # the four kinds of furniture, and "none" for a real figure

MAX_CANDIDATES = 12  # text blocks that a caption question offers
ON_PAGE = "on_page"  # the caption is printed on the page, but in none of the blocks
READ_LABELS = ("read", "none")
CAPTION_LABELS = (*(str(n) for n in range(1, MAX_CANDIDATES + 1)), "none")  # the number of a candidate, or no caption
TABLE_LABELS = ("same", "different")
ALL_LABELS = {*LABELS, *CAPTION_LABELS, *TABLE_LABELS, ON_PAGE, *READ_LABELS}
Box = tuple[float, float, float, float]  # left, top, right, bottom: fractions of the page, from its top left


@dataclass(frozen=True)
class Question:
    """Figure filtering: a picture that may be furniture. No question ever holds the name of the report."""

    ref: str
    page: int
    pages: int  # in the whole document
    image: bytes  # PNG
    caption: str
    box: Box
    guess: str  # the logistic regression's top category
    guess_p: float


@dataclass(frozen=True)
class Candidate:
    """A text block that may be the caption."""

    text: str
    page: int
    box: Box
    p: float | None  # the logistic regression's probability, None for a block that it doesn't consider
    refs: tuple[str, ...]


@dataclass(frozen=True)
class CaptionQuestion:
    """Caption correction: which of these blocks is the picture's caption?"""

    ref: str
    page: int
    pages: int
    image: bytes  # PNG
    box: Box
    candidates: tuple[Candidate, ...]  # the most likely one first, at most MAX_CANDIDATES
    others: tuple[tuple[int, Box], ...] = ()  # page and place of the other figures that these blocks could belong to
    on_page: bool = False  # the image is the whole page with the figure outlined, and the caption may be read from it


@dataclass(frozen=True)
class ReadQuestion:
    """Caption correction: the second reading of a caption that Docling didn't read. It doesn't say what the first one was."""

    ref: str
    page: int
    image: bytes  # PNG: the figure, outlined, and what is around it


@dataclass(frozen=True)
class Piece:
    """What a table question shows of one of the two tables."""

    page: int
    box: Box
    columns: int
    title: str
    header: tuple[str, ...]  # rows, cells joined with " | "
    rows: tuple[str, ...]  # the rows next to the page break


@dataclass(frozen=True)
class TableQuestion:
    """Table merging: does the second table continue the first one? Text only: Docling's JSON has no image of a table."""

    ref: str  # both tables, for the log
    first: Piece
    second: Piece
    between: tuple[str, ...]  # texts between the two
    guess_p: float  # the logistic regression's probability that it is one table
    image: None = None


AnyQuestion = Question | CaptionQuestion | ReadQuestion | TableQuestion


@dataclass(frozen=True)
class Answer:
    label: str  # one of the labels of its question
    confidence: float  # 0 to 1, as the model says it
    tier: str  # "vlm" or "frontier"
    model: str
    text: str = ""  # the caption, if the model read it from the page

    def __post_init__(self) -> None:
        if self.label not in ALL_LABELS:
            raise ValueError(f"unknown label: {self.label!r}")
        if not 0 <= self.confidence <= 1:  # also refuses nan
            raise ValueError(f"confidence not between 0 and 1: {self.confidence!r}")


class TierError(Exception):
    """A tier gave no usable answer (not running, timeout, refusal, nonsense). The cascade goes on without it."""


class Tier(Protocol):
    name: str
    model: str
    min_conf: float
    reads_pages: bool  # may read a caption from the image of the page
    only_confirms: bool  # decides only if it agrees with the logistic regression, otherwise the next tier is asked

    def ask(self, question: AnyQuestion) -> Answer:
        """Raises TierError, and nothing else, if there is no usable answer."""


class AnswerStore(Protocol):
    """Remembers answers, so that a model is never asked (or paid) twice for the same question, also after a crash."""

    def get(self, key: str) -> Answer | None: ...

    def put(self, key: str, answer: Answer) -> None: ...
