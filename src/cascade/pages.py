"""Images of whole pages, for the captions that Docling didn't read as text.

From the JSON if Docling saved them (generate_page_images=True), otherwise from the PDF with pdftoppm (poppler). Without
either there is no image, and the cascade only chooses between text blocks.
"""

from __future__ import annotations

import base64
import io
import logging
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from .types import Box

DPI = 200
RENDER_TIMEOUT_S = 60
MAX_SIDE = 1600  # pixels; more than for a figure, because small print has to stay readable
AROUND = 0.12  # of the page, that the close-up shows on every side of the figure
OUTLINE = (255, 0, 0)

log = logging.getLogger(__name__)


class Pages:
    """The page images of one document. Remembers the last one, because the figures of a page are asked about in a row."""

    def __init__(self, doc: dict, pdf: Path | None = None) -> None:
        self._doc, self._pdf = doc, pdf
        self._last: tuple[int, Image.Image | None] | None = None

    def get(self, page: int) -> Image.Image | None:
        if self._last is None or self._last[0] != page:
            self._last = page, self._load(page)
        return self._last[1]

    def _load(self, page: int) -> Image.Image | None:
        uri = ((self._doc["pages"].get(str(page)) or {}).get("image") or {}).get("uri") or ""
        try:
            if uri.startswith("data:"):
                data = base64.b64decode(uri.split(",", 1)[1])
            elif self._pdf is not None:
                command = ["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(DPI), "-png", str(self._pdf)]
                data = subprocess.run(command, capture_output=True, check=True, timeout=RENDER_TIMEOUT_S).stdout
            else:
                return None
            return Image.open(io.BytesIO(data)).convert("RGB")
        except (OSError, ValueError, subprocess.SubprocessError) as error:  # no pdftoppm, no such page, a broken image
            log.warning("no image of page %s (%s)", page, type(error).__name__)  # not the error itself: it holds the path
            return None


def show(page: Image.Image, box: Box, close_up: bool = False) -> bytes:
    """A PNG of the page with the figure outlined in red. close_up: only the figure and what is around it."""
    left, top, right, bottom = box
    image, width = page.copy(), max(2, page.width // 400)
    x0, y0, x1, y1 = left * page.width, top * page.height, right * page.width, bottom * page.height
    outline = (min(x0, x1) - width, min(y0, y1) - width, max(x0, x1) + width, max(y0, y1) + width)
    ImageDraw.Draw(image).rectangle(outline, outline=OUTLINE, width=width)
    if close_up:
        dx, dy = AROUND * page.width, AROUND * page.height
        area = max(0, outline[0] - dx), max(0, outline[1] - dy), min(page.width, outline[2] + dx), min(page.height, outline[3] + dy)
        image = image.crop(tuple(round(v) for v in area))
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()
