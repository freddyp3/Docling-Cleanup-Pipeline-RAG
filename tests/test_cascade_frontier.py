"""The frontier tier through the real Anthropic SDK, against a fake API on 127.0.0.1 (ANTHROPIC_BASE_URL).

Every test runs without any ANTHROPIC_* variable of this machine and with HOME and ANTHROPIC_CONFIG_DIR in tmp_path, so no
real credential is found and nothing leaves this machine. The key below is made up.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import socket
import time
import traceback
from collections.abc import Callable

import anthropic
import pytest
from PIL import Image

from src.cascade.cascade import Cascade
from src.cascade.frontier import BETA, FrontierTier
from src.cascade.question import SCHEMA, SYSTEM, Misconfigured, Unreachable, make_question, render
from src.cascade.types import Answer, TierError
from src.config import Settings
from src.pipeline.steps import Models, clean
from tests.test_cascade import PICTURES, Request, all_unsure, fake_server, prediction
from tests.test_pipeline import report

KEY = "made-up-key-for-the-tests"
SERVER_SECRET = "server-said-something-private"
CAPTION = "Figure 1: Confidential drill hole map"
FORBIDDEN = ("temperature", "top_p", "top_k", "thinking", "tool_choice", "stop_sequences", "tools")
REAL_BACKOFF = anthropic._base_client.SyncAPIClient._calculate_retry_timeout
SETTINGS = Settings(vlm_enabled=False, frontier_enabled=True, anthropic_api_key=KEY, frontier_timeout_s=5.0)


@pytest.fixture(autouse=True)
def no_real_credential(monkeypatch, tmp_path):
    import os

    for name in list(os.environ):
        if name.startswith("ANTHROPIC_") or name.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    # The SDK's own retries wait 0.5 s and more between tries: not in tests. The number of tries stays the same.
    monkeypatch.setattr(anthropic._base_client.SyncAPIClient, "_calculate_retry_timeout", lambda self, *a, **k: 0.0)


def question(caption: str = CAPTION):
    doc = {**report(caption), "name": "Secret Mining Corp report"}
    return make_question(doc, doc["pictures"][2], prediction(PICTURES[2]))


def message(text: object = '{"label": "logo", "confidence": 0.9}', **fields) -> dict:
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-answered", "stop_reason": "end_turn",
        "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 1, "output_tokens": 1}, **fields,
    }  # fmt: skip


def body(data: object) -> bytes:
    return json.dumps(data).encode()


def error_body(status: int) -> tuple:
    return status, body({"type": "error", "error": {"type": "some_error", "message": SERVER_SECRET}})


def replies(*answers: tuple) -> Callable[[Request], tuple]:
    """The answers in order, the last one again and again."""
    count = [0]

    def answer(request: Request) -> tuple:
        count[0] += 1
        return answers[min(count[0], len(answers)) - 1]

    return answer


def ask(monkeypatch, answer: Callable[[Request], tuple], settings: Settings = SETTINGS, q=None):
    """(Answer or the TierError, requests)."""
    with fake_server(answer) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        try:
            result = FrontierTier(settings).ask(q or question())
        except TierError as error:
            result = error
    return result, server.requests


def assert_clean(error: Exception) -> None:
    """Neither the key nor the server's message nor the caption, in the text or the formatted traceback."""
    shown = str(error) + repr(error) + "".join(traceback.format_exception(error))
    assert KEY not in shown and SERVER_SECRET not in shown and "Confidential" not in shown
    assert error.__cause__ is None and (error.__context__ is None or error.__suppress_context__)


# ---------- the request ----------


def test_the_request(monkeypatch):
    q = question()
    answer, [request] = ask(monkeypatch, replies((200, body(message()))), q=q)
    assert answer == Answer("logo", 0.9, "frontier", "claude-answered")
    assert request.path.startswith("/v1/messages")
    assert set(request.body) == {"model", "max_tokens", "fallbacks", "output_config", "system", "messages"}
    assert not set(request.body) & set(FORBIDDEN)
    assert request.headers["anthropic-beta"] == BETA
    assert request.headers["authorization"] == f"Bearer {KEY}"
    b = request.body
    assert (b["model"], b["max_tokens"], b["fallbacks"], b["system"]) == ("claude-opus-5-5", 4096, "default", SYSTEM)
    assert b["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert "minimum" not in json.dumps(b["output_config"]) and "maximum" not in json.dumps(b["output_config"])
    [user] = b["messages"]
    assert user["role"] == "user" and [c["type"] for c in user["content"]] == ["image", "text"]
    image, text = user["content"]
    assert image["source"]["type"] == "base64" and image["source"]["media_type"] == "image/png"
    data = base64.b64decode(image["source"]["data"], validate=True)
    assert data == q.image and Image.open(io.BytesIO(data)).format == "PNG" and max(Image.open(io.BytesIO(data)).size) <= 1024
    assert text["text"] == render(q) and json.dumps(CAPTION) in text["text"]  # the caption, quoted
    assert b"Secret" not in request.raw and b"report.json" not in request.raw


def test_the_key_from_the_environment_is_used_if_the_setting_is_empty(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY + "-env")
    _, [request] = ask(monkeypatch, replies((200, body(message()))), Settings(frontier_enabled=True))
    assert request.headers["authorization"] == f"Bearer {KEY}-env"


def test_the_client_is_made_at_the_first_ask_and_kept(monkeypatch):
    tier = FrontierTier(Settings(frontier_enabled=True))  # no credential anywhere: making the tier still works
    assert tier._client is None
    with fake_server(replies((200, body(message())))) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        tier = FrontierTier(SETTINGS)
        tier.ask(question())
        client = tier._client
        tier.ask(question())
    assert client is tier._client and len(server.requests) == 2


# ---------- reading the answer ----------


FALLBACK = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-fallback"}, "trigger": {"type": "refusal"}}
THINKING = {"type": "thinking", "thinking": "it looks like a map", "signature": "sig"}


def test_the_answer_is_read_past_thinking_and_fallback_blocks(monkeypatch):
    content = [
        {"type": "text", "text": '{"label": "logo", "confidence": 1}'},  # from the model that declined
        FALLBACK, THINKING, {"type": "text", "text": '{"label": "none", "confidence": 0.7}'},
    ]  # fmt: skip
    answer, _ = ask(monkeypatch, replies((200, body(message(content=content, model="claude-fallback")))))
    assert answer == Answer("none", 0.7, "frontier", "claude-fallback")


def test_text_before_a_fallback_block_is_not_used(monkeypatch):
    content = [{"type": "text", "text": '{"label": "logo", "confidence": 1}'}, FALLBACK, THINKING]
    error, _ = ask(monkeypatch, replies((200, body(message(content=content)))))
    assert type(error) is TierError


def test_text_in_two_blocks_is_joined(monkeypatch):
    content = [THINKING, {"type": "text", "text": '{"label": "other", '}, {"type": "text", "text": '"confidence": 0.6}'}]
    answer, _ = ask(monkeypatch, replies((200, body(message(content=content)))))
    assert (answer.label, answer.confidence) == ("other", 0.6)


@pytest.mark.parametrize("model", [None, "", 123, "m" * 101])
def test_without_a_usable_model_name_the_own_one_is_kept(monkeypatch, model):
    answer, _ = ask(monkeypatch, replies((200, body(message(model=model)))))
    assert answer.model == "claude-opus-5-5"


def test_a_missing_model_name(monkeypatch):
    data = message()
    del data["model"]
    answer, _ = ask(monkeypatch, replies((200, body(data))))
    assert answer.model == "claude-opus-5-5"


# ---------- failures ----------


@pytest.mark.parametrize("status, kind, requests", [
    (400, TierError, 1), (401, Misconfigured, 1), (402, Misconfigured, 1), (403, Misconfigured, 1), (404, Misconfigured, 1),
    (413, TierError, 1), (422, TierError, 1), (408, Unreachable, 3), (429, Unreachable, 3), (500, Unreachable, 3),
    (503, Unreachable, 3), (529, Unreachable, 3),
])  # fmt: skip
def test_status(monkeypatch, status, kind, requests):
    error, sent = ask(monkeypatch, replies(error_body(status)))
    assert type(error) is kind and len(sent) == requests and f"status {status}" in str(error)
    assert_clean(error)


def test_retry_after_is_obeyed_and_counted(monkeypatch):
    monkeypatch.setattr(anthropic._base_client.SyncAPIClient, "_calculate_retry_timeout", REAL_BACKOFF)  # a server that asks for 1 ms
    start = time.perf_counter()
    error, sent = ask(monkeypatch, replies((429, b"{}", 0, {"retry-after-ms": "1"})))
    assert type(error) is Unreachable and len(sent) == 3 and time.perf_counter() - start < 2


def test_500_then_an_answer(monkeypatch):
    answer, sent = ask(monkeypatch, replies(error_body(500), (200, body(message()))))
    assert answer.label == "logo" and len(sent) == 2


def test_a_refused_connection(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
    with pytest.raises(Unreachable) as e:
        FrontierTier(SETTINGS).ask(question())
    assert "APIConnectionError" in str(e.value)
    assert_clean(e.value)


BAD_BASE_URLS = [
    "https://api.anthropic.com:abc", "\thttp://127.0.0.1:1", "http://[::1", "http://[1:2:3:4:5:6:7:8:9]", "http://[::ffff:999.1.1.1]",
    "http://ab\u200bcd", "http://\u3002", "http://\udcff", "http://127.0.0.1:1#\x7f", "http://127.0.0.1:1?x=\x7f",
]  # fmt: skip


@pytest.mark.parametrize("url", BAD_BASE_URLS)
def test_a_base_url_that_is_not_an_address_is_misconfigured(monkeypatch, url):
    """The SDK lets httpx2.InvalidURL (no AnthropicError, no ValueError) out of anthropic.Anthropic() for these."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("looked up"))
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    with pytest.raises(Misconfigured) as e:
        FrontierTier(SETTINGS).ask(question())
    assert str(e.value) == "ANTHROPIC_BASE_URL is not a valid address"
    assert_clean(e.value)


def test_a_bad_base_url_stops_no_document(monkeypatch):
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com:abc")
    doc = report()
    out, summary = clean(copy.deepcopy(doc), all_unsure(Models.load()), Cascade([FrontierTier(SETTINGS)]))
    assert (summary["asked_frontier"], summary["failed_frontier"]) == (1, 1)  # given up at once
    assert out == clean(copy.deepcopy(doc), all_unsure(Models.load()))[0]


def test_a_server_that_hangs(monkeypatch):
    start = time.perf_counter()
    settings = Settings(frontier_enabled=True, anthropic_api_key=KEY, frontier_timeout_s=0.3)
    error, sent = ask(monkeypatch, lambda r: (200, body(message()), 30), settings)
    assert type(error) is Unreachable and "APITimeoutError" in str(error) and len(sent) == 3
    assert time.perf_counter() - start < 4


@pytest.mark.parametrize("data", [
    body(message(content=[], stop_reason="refusal")),
    body(message(stop_reason="max_tokens")),
    body(message(stop_reason="tool_use")),
    body(message(stop_reason="pause_turn")),
    body(message(stop_reason="a-reason-nobody-knows")),
    body(message(stop_reason=None)),
    body(message(content=[THINKING])),
    body(message(content=[])),
    body(message(content=[{"type": "image", "source": {}}])),
    body(message(text=None)),
    body(message(text=123)),
    body(message(content=None)),
    body(message(content="a string")),
    body(message(content=[{"type": "text", "text": '{"label": "logo", "confidence": 0.9}'}, {"type": "text", "text": None}])),
    body({}), body([]), body(None), body("x"), body(1),
    b"<html><body>Bad gateway</body></html>", b"", b"[" * 100_000, b'{"a": ' * 50_000,
    body(message(text='{"label": "chart", "confidence": 0.9}')),
    body(message(text='{"label": "logo", "confidence": 7}')),
    body(message(text='{"label": "logo", "confidence": 0.9, "why": "small"}')),
    body(message(text="It is a logo.")),
])  # fmt: skip
def test_nonsense_is_a_tier_error(monkeypatch, data):
    error, sent = ask(monkeypatch, replies((200, data)))
    assert type(error) is TierError and len(sent) == 1
    assert_clean(error)
    assert "a-reason-nobody-knows" not in str(error)


def test_html_with_its_content_type(monkeypatch):
    html = b"<html><body>" + SERVER_SECRET.encode() + b"</body></html>"
    error, sent = ask(monkeypatch, replies((200, html, 0, {"Content-Type": "text/html"})))
    assert type(error) is TierError and len(sent) == 1
    assert_clean(error)


def test_the_stop_reason_is_named(monkeypatch):
    error, _ = ask(monkeypatch, replies((200, body(message(content=[], stop_reason="refusal")))))
    assert "refusal" in str(error)


# ---------- no credential ----------


def test_no_credential_with_an_empty_config_dir(monkeypatch):
    error, sent = ask(monkeypatch, replies((200, body(message()))), Settings(frontier_enabled=True))
    assert type(error) is Misconfigured and sent == []  # the SDK's CredentialsError: the profile isn't there
    assert_clean(error)


def test_no_credential_at_all(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR")  # HOME is still tmp_path: no profile anywhere
    error, sent = ask(monkeypatch, replies((200, body(message()))), Settings(frontier_enabled=True))
    assert type(error) is Misconfigured and "ANTHROPIC_API_KEY" in str(error) and sent == []  # the SDK's TypeError
    assert_clean(error)


def test_an_sdk_that_does_not_take_the_call_is_not_called_a_missing_key(monkeypatch):
    """A TypeError of another kind (here: a version of the SDK without `fallbacks`) must not tell the user to set the key."""
    from anthropic.resources.beta.messages.messages import Messages

    calls = []

    def create(self, *, model, max_tokens, betas, output_config, system, messages):  # no fallbacks: a real TypeError
        calls.append(model)

    monkeypatch.setattr(Messages, "create", create)
    error, sent = ask(monkeypatch, replies((200, body(message()))))
    assert type(error) is Misconfigured and "ANTHROPIC_API_KEY" not in str(error) and "SDK" in str(error) and sent == []
    assert_clean(error)
    _, counts = Cascade([FrontierTier(SETTINGS)]).resolve(report(), [prediction(ref) for ref in PICTURES[:5]])
    assert counts["failed_frontier"] == 1 and calls == []  # given up at once, like a wrong key


def test_a_key_that_cannot_be_sent_is_given_up_at_once(monkeypatch):
    settings = Settings(vlm_enabled=False, frontier_enabled=True, anthropic_api_key="sk-ant-\udcff")
    error, sent = ask(monkeypatch, replies((200, body(message()))), settings)
    assert type(error) is Misconfigured and "ANTHROPIC_API_KEY" in str(error) and sent == []
    assert_clean(error)


def test_a_wrong_key_costs_one_request_for_a_whole_document(monkeypatch):
    with fake_server(replies(error_body(401))) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        out, counts = Cascade([FrontierTier(SETTINGS)]).resolve(report(), [prediction(ref) for ref in PICTURES[:5]])
    assert len(server.requests) == 1 and (counts["asked_frontier"], counts["failed_frontier"]) == (1, 1)
    assert [p["rule"] for p in out] == ["pass_on"] * 5


def test_the_tier_is_given_up_after_three_dead_pictures(monkeypatch):
    with fake_server(replies(error_body(529))) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        _, counts = Cascade([FrontierTier(SETTINGS)]).resolve(report(), [prediction(ref) for ref in PICTURES[:5]])
    assert len(server.requests) == 9 and counts["asked_frontier"] == 3  # 3 pictures, 3 tries each


# ---------- nothing leaks ----------


def test_no_key_server_message_or_caption_in_logs_or_reprs(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)  # as if the application logged everything
    preds = [prediction(PICTURES[2])]
    doc = {**report(CAPTION), "name": "Secret Mining Corp report"}
    for answer in (replies(error_body(401)), replies(error_body(429)), replies(error_body(400)), replies((200, body(message())))):
        with fake_server(answer) as server:
            monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
            tier = FrontierTier(SETTINGS)
            Cascade([tier]).resolve(doc, preds)
    assert caplog.records  # the cascade's warnings, and the SDK's retries
    for shown in (caplog.text, repr(tier), repr(SETTINGS)):
        for secret in (KEY, SERVER_SECRET, "Confidential", "Secret"):
            assert secret not in shown, (secret, shown)
    assert "frontier gave no answer for #/pictures/2" in caplog.text


def test_a_password_in_the_base_url_is_not_logged(monkeypatch, caplog):
    """httpx2 logs every URL at INFO, unless frontier.py sets its logger."""
    caplog.set_level(logging.INFO)  # as Celery does it
    with fake_server(replies((200, body(message())))) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url.replace("http://", "http://user:secretpw@"))
        assert FrontierTier(SETTINGS).ask(question()).label == "logo"
        assert "secretpw" not in caplog.text
        caplog.set_level(logging.INFO, logger="httpx2")  # shows that this test can see a leak
        FrontierTier(SETTINGS).ask(question())
        assert "secretpw" in caplog.text


# ---------- in the cascade ----------


def test_from_settings_builds_the_frontier_tier_only_if_it_is_on():
    assert Cascade.from_settings(Settings(vlm_enabled=False)).tiers == []
    [tier] = Cascade.from_settings(Settings(vlm_enabled=False, frontier_enabled=True)).tiers
    assert isinstance(tier, FrontierTier) and (tier.name, tier.model, tier.min_conf) == ("frontier", "claude-opus-5-5", 0.5)


def test_with_both_on_a_dead_vlm_comes_first_and_the_frontier_model_answers(monkeypatch):
    pytest.importorskip("src.cascade.vlm")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    settings = Settings(vlm_enabled=True, vlm_url=dead, vlm_timeout_s=1.0, frontier_enabled=True, anthropic_api_key=KEY)
    with fake_server(replies((200, body(message(text='{"label": "logo", "confidence": 0.8}'))))) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        cascade = Cascade.from_settings(settings)
        out, counts = cascade.resolve(report(), [prediction(ref) for ref in PICTURES[:4]])
    assert [t.name for t in cascade.tiers] == ["vlm", "frontier"]
    assert all(p["tier"] == "frontier" and p["rule"] == "remove" for p in out) and len(server.requests) == 4
    assert (counts["asked_vlm"], counts["failed_vlm"], counts["solved_frontier"]) == (3, 3, 4)
