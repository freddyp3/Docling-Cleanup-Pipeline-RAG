"""Tier 2 of the cascade: a small vision model on this machine, served by Ollama (POST /api/chat).

The answer is forced into the schema by Ollama's `format`, and checked again by parse_answer: a small model can still send
nonsense. Everything that can go wrong with the server becomes a TierError, so a dead or lying model only means that
the result is as without it.

vlm_url may hold a user and a password. httpx logs every request at INFO with the full URL, and Celery puts the root logger
on INFO, so the logger `httpx` is set to WARNING here. Error texts name only the kind of error and the status code, never
the URL or what the server said.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import TYPE_CHECKING

import httpx

from .question import Misconfigured, Prompt, Unreachable, make_prompt, parse_answer
from .types import Answer, AnyQuestion, TierError

if TYPE_CHECKING:
    from src.config import Settings

logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO line holds the URL, password included

MAX_CONNECT_S = 5.0  # a server on this machine either takes the connection at once, or isn't there
NUM_PREDICT = 200  # tokens; a small model that repeats itself at temperature 0 stops
UNREACHABLE = {408, 429}  # and every 5xx
MISCONFIGURED = {401, 403, 404}  # Ollama: 404 is a model that wasn't pulled


class VlmTier:
    """The URL is kept private: it never shows in repr() or in an error."""

    name = "vlm"
    reads_pages = False  # a small model invents text too easily
    only_confirms = True  # and is often sure and wrong: against the logistic regression, the frontier model decides

    def __init__(self, settings: Settings) -> None:
        self.model = settings.vlm_model
        self.min_conf = settings.vlm_min_conf
        self._url = settings.vlm_url.rstrip("/") + "/api/chat"
        self._timeout = httpx.Timeout(settings.vlm_timeout_s, connect=min(MAX_CONNECT_S, settings.vlm_timeout_s))

    def __repr__(self) -> str:
        return f"VlmTier(model={self.model!r}, min_conf={self.min_conf!r})"

    def ask(self, question: AnyQuestion) -> Answer:
        prompt = make_prompt(question)
        label, confidence = parse_answer(self._content(self._post(self._body(prompt, question.image))), prompt.labels)
        return Answer(label, confidence, self.name, self.model)

    def _body(self, prompt: Prompt, image: bytes | None) -> dict:
        """What is sent: the image is already a prepared PNG (see question.prepare_image). A table question has none."""
        images = {} if image is None else {"images": [base64.b64encode(image).decode("ascii")]}
        return {
            "model": self.model,
            "stream": False,
            "format": prompt.schema,
            "options": {"temperature": 0, "num_predict": NUM_PREDICT},
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.text, **images},
            ],
        }

    def _post(self, body: dict) -> httpx.Response:
        """One request, without a connection pool (safe after a fork), a proxy from the environment, or redirects."""
        try:
            response = httpx.post(self._url, json=body, timeout=self._timeout, trust_env=False, follow_redirects=False)
        except httpx.UnsupportedProtocol:  # a TransportError too, so first: VLM_URL without http://, or empty
            raise Misconfigured("VLM_URL is not an http address") from None
        except httpx.TransportError as error:  # connection refused or closed, timeout
            raise Unreachable(f"no answer from the local model ({type(error).__name__})") from None
        except httpx.InvalidURL:  # not an HTTPError
            raise Misconfigured("VLM_URL is not a valid address") from None
        except httpx.HTTPError as error:
            raise TierError(f"the local model's answer couldn't be read ({type(error).__name__})") from None
        except ValueError:  # neither: idna's IDNAError (a UnicodeError) for a host such as "xn--", which httpx lets through
            raise Misconfigured("VLM_URL is not a valid address") from None
        status = response.status_code
        if status in UNREACHABLE or status >= 500:
            raise Unreachable(f"the local model's server answered {status}")
        if status in MISCONFIGURED:
            raise Misconfigured(f"the local model's server answered {status}: check VLM_URL and VLM_MODEL")
        if status != 200:
            raise TierError(f"the local model's server answered {status}")
        return response

    @staticmethod
    def _content(response: httpx.Response) -> str:
        """The model's text from Ollama's answer. Anything else than what Ollama sends is a TierError."""
        try:
            body = json.loads(response.content)
        except (ValueError, RecursionError):  # not JSON, not UTF-8, or nested too deep
            raise TierError("the local model's server sent no JSON") from None
        if not isinstance(body, dict) or "error" in body:
            raise TierError("the local model's server sent no answer")
        if body.get("done_reason") == "length":
            raise TierError("the local model's answer was cut off")
        message = body.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise TierError("the local model's server sent no message")
        return message["content"]
