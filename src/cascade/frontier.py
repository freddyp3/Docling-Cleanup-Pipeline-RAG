"""Tier 3 of the cascade: a frontier model, through the official Anthropic SDK, with a structured output.

Off unless FRONTIER_ENABLED, because it sends pictures and text from the reports to another company. It asks exactly what the VLM asks
(question.py), and isn't told what the VLM said. Everything the API or the network can do wrong becomes a TierError whose text
names only the kind of error and the status code: the SDK's own error texts quote the server's message.
"""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING

import anthropic
import httpx2  # the SDK's HTTP library (a dependency of anthropic 1.x): its InvalidURL is no AnthropicError
from anthropic.types.beta import BetaMessage

from .question import Misconfigured, Unreachable, make_prompt, parse_answer, parse_reading
from .types import Answer, AnyQuestion, TierError

if TYPE_CHECKING:
    from src.config import Settings

BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 4096  # the answer needs about 20; this leaves room for a fallback model's thinking
MAX_RETRIES = 2  # the SDK's own, for 408, 409, 429, 5xx and lost connections
NO_CREDENTIAL = "Could not resolve authentication method"  # the start of the SDK's TypeError when it finds no credential
STOP_REASONS = ("max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal", "model_context_window_exceeded")

# At DEBUG the SDK logs the whole request (caption and image), httpx2 logs every URL at INFO. Neither belongs in a log.
logging.getLogger("anthropic").setLevel(logging.INFO)
logging.getLogger("httpx2").setLevel(logging.WARNING)

MISCONFIGURED = (
    anthropic.AuthenticationError,  # 401: wrong key
    anthropic.PermissionDeniedError,  # 403
    anthropic.NotFoundError,  # 404: unknown model
    anthropic.PaymentRequiredError,  # 402: no credit
    anthropic.CredentialsError,  # a broken "ant auth login" profile
)
UNREACHABLE = (
    anthropic.RateLimitError,  # 429
    anthropic.RequestTimeoutError,  # 408
    anthropic.InternalServerError,  # 5xx, 529 overloaded too
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
)


class FrontierTier:
    name = "frontier"
    reads_pages = True
    only_confirms = False

    def __init__(self, settings: Settings) -> None:
        self.model = settings.frontier_model
        self.min_conf = settings.frontier_min_conf
        self._timeout = settings.frontier_timeout_s
        self._api_key = settings.anthropic_api_key  # None: the SDK looks for one (ANTHROPIC_API_KEY, a profile)
        self._client: anthropic.Anthropic | None = None

    def __repr__(self) -> str:
        return f"FrontierTier(model={self.model!r}, min_conf={self.min_conf!r})"

    def ask(self, question: AnyQuestion) -> Answer:
        prompt = make_prompt(question)
        content: list[dict] = [{"type": "text", "text": prompt.text}]
        if question.image is not None:  # a table question has none
            data = base64.b64encode(question.image).decode()
            content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
        try:
            if self._client is None:  # here, not in __init__: finding the credential can fail, and is then a TierError
                self._client = self._make_client()
            # Never temperature, top_p, top_k, thinking, tool_choice or a last assistant message (prefill): all refused with 400.
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                betas=[BETA],
                fallbacks="default",
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": prompt.schema}},
                system=prompt.system,
                messages=[{"role": "user", "content": content}],
            )
        except MISCONFIGURED as error:
            raise Misconfigured(f"the frontier model refused the setup: {_kind(error)}") from None
        except TypeError as error:  # the SDK found no credential at all, or doesn't take this call (another version)
            if NO_CREDENTIAL in str(error):
                raise Misconfigured("no credential for the frontier model: set ANTHROPIC_API_KEY") from None
            raise Misconfigured("the installed anthropic SDK doesn't take this call (TypeError): check its version") from None
        except httpx2.InvalidURL:  # neither an AnthropicError nor a ValueError
            raise Misconfigured("ANTHROPIC_BASE_URL is not a valid address") from None
        except UNREACHABLE as error:
            raise Unreachable(f"the frontier model can't be reached: {_kind(error)}") from None
        except anthropic.AnthropicError as error:  # another status (400, 413, 422, ...), or a response the SDK can't read
            raise TierError(f"the frontier model gave no answer: {_kind(error)}") from None
        except UnicodeEncodeError:  # a lone surrogate, from a byte in the environment that isn't UTF-8
            raise Misconfigured("ANTHROPIC_API_KEY has a character that can't be sent") from None
        except (ValueError, RecursionError):  # a 200 whose body isn't JSON, or is nested too deep
            raise TierError("the frontier model's response is not JSON") from None
        if prompt.reads:
            label, confidence, read = parse_reading(_text(response), prompt.labels)
        else:
            (label, confidence), read = parse_answer(_text(response), prompt.labels), ""
        model = getattr(response, "model", None)
        return Answer(label, confidence, self.name, model if isinstance(model, str) and 0 < len(model) <= 100 else self.model, read)

    def _make_client(self) -> anthropic.Anthropic:
        """The SDK reads ANTHROPIC_BASE_URL here: a value that isn't an address (a port such as "abc", a leading tab, "http://[::1")
        raises httpx2.InvalidURL. That is a setup error, so the tier is given up at once, like a wrong key."""
        key = {"api_key": self._api_key} if self._api_key else {}
        try:
            return anthropic.Anthropic(timeout=self._timeout, max_retries=MAX_RETRIES, **key)
        except (httpx2.InvalidURL, ValueError):  # ValueError: not seen, but here it can only be the setup, never a response
            raise Misconfigured("ANTHROPIC_BASE_URL is not a valid address") from None


def _kind(error: Exception) -> str:
    """The class of the error and the status code. Never str(error): that has the server's message."""
    status = getattr(error, "status_code", None)
    return type(error).__name__ + (f" (status {status})" if type(status) is int else "")


def _text(response: object) -> str:
    """The text of the model that answered: the text blocks after the last fallback block. Text before one is from a model that
    declined. Thinking and other blocks are skipped."""
    if not isinstance(response, BetaMessage):  # a 200 with [], "x" or null
        raise TierError("the frontier model's response is not a message")
    stop = response.stop_reason
    if stop != "end_turn":
        raise TierError(f"the frontier model stopped with {stop if stop in STOP_REASONS else 'an unknown reason'}")
    blocks = response.content
    if not isinstance(blocks, list):
        raise TierError("the frontier model's response has no content")
    types = [getattr(block, "type", None) for block in blocks]
    start = max((i + 1 for i, kind in enumerate(types) if kind == "fallback"), default=0)
    texts = [getattr(block, "text", None) for block, kind in zip(blocks[start:], types[start:]) if kind == "text"]
    if not texts or not all(isinstance(text, str) for text in texts):
        raise TierError("the frontier model's response has no text")
    return "".join(texts)
