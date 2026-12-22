"""The VLM tier against a real local HTTP server that plays Ollama, and the pipeline with --cascade end to end.

No test uses the default vlm_url: Ollama may be running on this machine (port 11434). Every server is the fake one from
tests/test_cascade.py, on a free port of 127.0.0.1.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import re
import socket
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
from PIL import Image

from src.cascade.cascade import Cascade
from src.cascade.question import SCHEMA, SYSTEM, Misconfigured, Unreachable, make_question, render
from src.cascade.types import Answer, TierError
from src.cascade.vlm import VlmTier
from src.config import Settings
from src.pipeline import __main__ as cli
from src.pipeline.steps import Models, clean
from tests.test_cascade import PICTURES, Request, all_unsure, fake_server, prediction
from tests.test_pipeline import report

REPO = Path(__file__).resolve().parents[1]
SECRET_NAME = "Secret Mining Corp"  # a report name that must never be sent
OK = {"model": "qwen2.5vl:3b", "message": {"role": "assistant", "content": '{"label": "logo", "confidence": 0.9}'}, "done": True,
      "done_reason": "stop"}  # fmt: skip


def ollama(content: str = '{"label": "logo", "confidence": 0.9}', **extra) -> bytes:
    return json.dumps({**OK, "message": {"role": "assistant", "content": content}, **extra}).encode()


def question(doc: dict | None = None, i: int = 6):
    doc = doc or report()
    return make_question(doc, doc["pictures"][i], prediction(PICTURES[i]))


def tier(url: str, **settings) -> VlmTier:
    return VlmTier(Settings(vlm_url=url, **{"vlm_timeout_s": 5.0, **settings}))


def free_port() -> int:
    """A port on which nothing listens (it was free a moment ago): a refused connection."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- the request ----------


def test_the_request_is_what_ollama_expects():
    big = Image.new("RGB", (3000, 1500), "black")
    buf = io.BytesIO()
    big.save(buf, "PNG")
    doc = {**report(), "name": SECRET_NAME, "origin": {"filename": f"{SECRET_NAME}.pdf"}}
    doc["pictures"][6]["image"] = {"uri": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}
    q = question(doc)
    with fake_server(lambda r: (200, ollama())) as server:
        answer = tier(server.url + "/", vlm_model="small-vl", vlm_min_conf=0.7).ask(q)
    assert answer == Answer("logo", 0.9, "vlm", "small-vl")
    [r] = server.requests
    assert r.path == "/api/chat" and r.headers["content-type"] == "application/json"
    assert r.body == {
        "model": "small-vl",
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_predict": 200},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": render(q), "images": [base64.b64encode(q.image).decode()]},
        ],
    }
    image = r.body["messages"][1]["images"][0]
    assert not image.startswith("data:")
    sent = Image.open(io.BytesIO(base64.b64decode(image, validate=True)))
    assert sent.format == "PNG" and sent.size == (1024, 512)
    assert b"Secret" not in r.raw and b"Mining" not in r.raw and b".pdf" not in r.raw


def test_name_model_and_min_conf_come_from_the_settings():
    t = VlmTier(Settings(vlm_model="m", vlm_min_conf=0.42))
    assert (t.name, t.model, t.min_conf) == ("vlm", "m", 0.42)


@pytest.mark.parametrize("answer, expected", [
    ('{"label": "none", "confidence": 1}', ("none", 1.0)), ('{"confidence": 0, "label": "decorative"}', ("decorative", 0.0)),
])  # fmt: skip
def test_answers_are_read(answer, expected):
    with fake_server(lambda r: (200, ollama(answer))) as server:
        a = tier(server.url).ask(question())
    assert (a.label, a.confidence, a.tier, a.model) == (*expected, "vlm", "qwen2.5vl:3b")


# ---------- failures: each gives the right class ----------


def closed_half_way(request: Request) -> tuple:
    return 200, b'{"message": {"content": "{\\"label', 0, {"Content-Length": "500"}


def no_answer(request: Request) -> tuple:
    raise ConnectionError("the server drops the connection")


@pytest.mark.parametrize("reply, kind", [
    ((302, b"", 0, {"Location": "http://127.0.0.1:1/api/chat"}), TierError),
    ((400, b'{"error": "bad"}'), TierError),
    ((401, b'{"error": "who are you"}'), Misconfigured),
    ((403, b"{}"), Misconfigured),
    ((404, b'{"error": "model \\"qwen2.5vl:3b\\" not found, try pulling it first"}'), Misconfigured),
    ((408, b""), Unreachable),
    ((413, b""), TierError),
    ((429, b""), Unreachable),
    ((500, b'{"error": "out of memory"}'), Unreachable),  # the server's text is never in the error, see the password test
    ((503, b""), Unreachable),
    ((200, b"<html>not json</html>"), TierError),
    ((200, b""), TierError),
    ((200, b"\xff\xfe\xfa"), TierError),
    ((200, b"[]"), TierError),
    ((200, b'"x"'), TierError),
    ((200, b"null"), TierError),
    ((200, b"{}"), TierError),
    ((200, b'{"error": "something went wrong"}'), TierError),
    ((200, json.dumps({**OK, "error": "late"}).encode()), TierError),
    ((200, json.dumps({**OK, "message": None}).encode()), TierError),
    ((200, json.dumps({**OK, "message": "logo"}).encode()), TierError),
    ((200, json.dumps({**OK, "message": {"role": "assistant", "content": None}}).encode()), TierError),
    ((200, json.dumps({**OK, "message": {"role": "assistant"}}).encode()), TierError),
    ((200, json.dumps({**OK, "message": {"content": ["logo"]}}).encode()), TierError),
    ((200, ollama('{"label": "logo", "conf', done_reason="length")), TierError),
    ((200, ollama('{"label": "logo", "confidence": 0.9}', done_reason="length")), TierError),  # cut off, even if it parses
    ((200, ollama('{"label": "chart", "confidence": 0.9}')), TierError),
    ((200, ollama('{"label": "logo", "confidence": 7}')), TierError),
    ((200, ollama('{"label": "logo", "confidence": true}')), TierError),
    ((200, ollama("It is a logo.")), TierError),
    ((200, ollama("[" * 100_000)), TierError),
    ((200, b"[" * 100_000), TierError),
    ((200, b'{"a": ' * 100_000), TierError),
])  # fmt: skip
def test_each_failure_has_the_right_class(reply, kind):
    with fake_server(lambda r: reply) as server, pytest.raises(TierError) as e:
        tier(server.url).ask(question())
    assert type(e.value) is kind
    assert len(server.requests) == 1  # no retry, no redirect followed
    assert e.value.__cause__ is None and (e.value.__context__ is None or e.value.__suppress_context__)  # nothing of httpx's error


@pytest.mark.parametrize("answer", [closed_half_way, no_answer])
def test_a_connection_closed_half_way_is_unreachable(answer):
    with fake_server(answer) as server, pytest.raises(Unreachable):
        tier(server.url).ask(question())
    assert len(server.requests) == 1


def test_a_refused_connection_is_unreachable():
    with pytest.raises(Unreachable) as e:
        tier(f"http://127.0.0.1:{free_port()}").ask(question())
    assert str(e.value) == "no answer from the local model (ConnectError)"  # the kind of error only, not httpx's text


def test_a_server_that_hangs_is_unreachable_after_the_timeout():
    import time

    with fake_server(lambda r: (200, ollama(), 60)) as server:
        start = time.perf_counter()
        with pytest.raises(Unreachable) as e:
            tier(server.url, vlm_timeout_s=0.3).ask(question())
        assert str(e.value) == "no answer from the local model (ReadTimeout)"
        assert 0.25 < time.perf_counter() - start < 2
    assert len(server.requests) == 1


@pytest.mark.parametrize("url", ["localhost:11434", "", "ftp://127.0.0.1:1", "http://\x00"])
def test_an_address_that_is_not_one_is_misconfigured(url, monkeypatch):
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(Misconfigured):
        VlmTier(Settings(vlm_url=url)).ask(question())


@pytest.mark.parametrize("url", ["http://xn--", "http://xn--zz", "http://xn--8", "http://xn--:", "http://user:secretpw@xn--/"])
def test_a_host_that_idna_refuses_is_misconfigured_and_stops_no_document(url, monkeypatch):
    """httpx lets idna's IDNAError (a ValueError, not an httpx error) out of httpx.post for these hosts."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("looked up"))
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(Misconfigured) as e:
        VlmTier(Settings(vlm_url=url)).ask(question())
    shown = str(e.value) + "".join(traceback.format_exception(e.value))
    assert str(e.value) == "VLM_URL is not a valid address" and "secretpw" not in shown and "xn--" not in shown
    doc = report()
    out, summary = clean(copy.deepcopy(doc), all_unsure(Models.load()), Cascade([VlmTier(Settings(vlm_url=url))]))
    assert (summary["asked_vlm"], summary["failed_vlm"]) == (1, 1)  # given up at once
    assert out == clean(copy.deepcopy(doc), all_unsure(Models.load()))[0]


@pytest.mark.parametrize("timeout, connect", [(60.0, 5.0), (0.3, 0.3)])
def test_the_connect_timeout_is_at_most_5_s(timeout, connect, monkeypatch):
    """A server on this machine takes the connection at once: a dead address must not cost the whole read timeout."""
    seen = []

    def create_connection(address, timeout=None, *args, **kwargs):
        seen.append(timeout)
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(socket, "create_connection", create_connection)
    with pytest.raises(Unreachable):
        tier("http://127.0.0.1:9", vlm_timeout_s=timeout).ask(question())
    assert seen == [connect]


def test_a_broken_host_is_unreachable_without_asking_the_network(monkeypatch):
    """httpx 0.29 calls "http://[bad" a ConnectError, after a name lookup that is stopped here."""
    looked_up = []

    def getaddrinfo(host, *args, **kwargs):
        looked_up.append(host)
        raise socket.gaierror(socket.EAI_NONAME, "not known")

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    with pytest.raises(Unreachable):
        tier("http://[bad").ask(question())
    assert looked_up  # the lookup was the stopped one


def test_a_proxy_in_the_environment_is_not_used(monkeypatch):
    dead = f"http://127.0.0.1:{free_port()}"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, dead)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    with fake_server(lambda r: (200, ollama())) as server:
        assert tier(server.url).ask(question()).label == "logo"
        import httpx  # the test can see a proxy: httpx with the environment goes to the dead one

        with pytest.raises(httpx.ConnectError):
            httpx.post(server.url + "/api/chat", json={}, trust_env=True)
    assert len(server.requests) == 1


# ---------- nothing leaks ----------


def test_the_password_in_the_url_shows_up_nowhere(caplog):
    caplog.set_level(logging.INFO)  # as Celery does it
    root_before = logging.getLogger().level
    seen: list[str] = []
    replies = [(200, ollama()), (500, b'{"error": "secretpw"}'), (404, b"secretpw"), (200, ollama("secretpw")), (200, ollama(), 60)]
    with fake_server(lambda r: replies[len(server.requests) - 1]) as server:
        url = server.url.replace("http://", "http://user:secretpw@")
        t = tier(url)
        seen.append(repr(t))
        assert t.ask(question()).label == "logo"
        auth = server.requests[0].headers["authorization"]  # httpx sends it as basic auth, as asked
        assert base64.b64decode(auth.split()[1]) == b"user:secretpw"
        for _ in range(3):
            with pytest.raises(TierError) as e:
                t.ask(question())
            seen += [str(e.value), repr(e.value), "".join(traceback.format_exception(e.value))]
        # a hang, through the cascade, whose log line has the error text
        out, counts = Cascade([tier(url, vlm_timeout_s=0.2)]).resolve(report(), [prediction(PICTURES[6])])
        assert counts["failed_vlm"] == 1 and out == [prediction(PICTURES[6])]
    for bad in (  # a refused connection, and an address that isn't one
        f"http://user:secretpw@127.0.0.1:{free_port()}",
        url.replace("http", "localhost", 1),
    ):
        with pytest.raises(TierError) as e:
            tier(bad).ask(question())
        seen += [str(e.value), repr(e.value), "".join(traceback.format_exception(e.value))]
    seen.append(caplog.text)
    assert "HTTP Request" not in caplog.text and "vlm gave no answer for #/pictures/6" in caplog.text
    assert not [s for s in seen if "secretpw" in s or "127.0.0.1" in s]
    assert logging.getLogger("httpx").getEffectiveLevel() == logging.WARNING
    assert logging.getLogger().level == root_before


def test_without_the_logger_setting_httpx_would_log_the_password(caplog):
    """Shows that the test above can see a leak: the reason for the line in vlm.py."""
    caplog.set_level(logging.INFO, logger="httpx")
    with fake_server(lambda r: (200, ollama())) as server:
        tier(server.url.replace("http://", "http://user:secretpw@")).ask(question())
    assert "secretpw" in caplog.text


# ---------- in the cascade ----------


def test_from_settings_builds_only_the_vlm_tier():
    cascade = Cascade.from_settings(Settings(vlm_enabled=True, vlm_url="http://127.0.0.1:1"))
    assert [type(t) for t in cascade.tiers] == [VlmTier]
    assert [type(t) for t in Cascade.from_settings(Settings()).tiers] == [VlmTier]  # on by default
    assert Cascade.from_settings(Settings(vlm_enabled=False)).tiers == []


def test_the_vlm_tier_needs_neither_anthropic_nor_the_other_packages():
    code = (
        "import sys\n"
        "BLOCKED = ('anthropic', 'httpx2', 'celery', 'redis', 'psycopg', 'dotenv')\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if any(name == b or name.startswith(b + '.') for b in BLOCKED): raise ImportError(f'imported {name}')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from src.cascade.cascade import Cascade\n"
        "from src.config import Settings\n"
        "c = Cascade.from_settings(Settings(vlm_enabled=True, vlm_url='http://127.0.0.1:1', frontier_enabled=False))\n"
        "print([type(t).__name__ for t in c.tiers])\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False, timeout=60)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "['VlmTier']"


def test_a_dead_server_is_given_up_after_three_requests():
    with fake_server(lambda r: (503, b"")) as server:
        out, counts = Cascade([tier(server.url)]).resolve(report(), [prediction(ref) for ref in PICTURES])
    assert len(server.requests) == counts["asked_vlm"] == counts["failed_vlm"] == 3
    assert all(p["rule"] == "pass_on" for p in out)


def test_a_wrong_model_is_given_up_at_once():
    with fake_server(lambda r: (404, b'{"error": "model not found"}')) as server:
        _, counts = Cascade([tier(server.url)]).resolve(report(), [prediction(ref) for ref in PICTURES])
    assert len(server.requests) == counts["asked_vlm"] == 1


# ---------- python -m src.pipeline --file x.json --cascade ----------


@pytest.fixture(scope="module")
def unsure() -> Models:
    return all_unsure(Models.load())


@pytest.fixture
def pipeline(tmp_path, monkeypatch, unsure):
    """Runs cli.main() on report() under a file name that must not be sent, with the all-unsure models. Returns a function
    of the settings (None: without --cascade) that gives what was printed and the cleaned document."""
    path = tmp_path / f"{SECRET_NAME}.json"
    path.write_text(json.dumps(report()))
    monkeypatch.setattr(Models, "load", classmethod(lambda cls, folder=None: unsure))

    def run(settings: Settings | None, capsys) -> tuple[str, dict]:
        out = tmp_path / ("with.json" if settings else "without.json")
        monkeypatch.setattr(Settings, "load", classmethod(lambda cls, env=None, env_file=None: settings or pytest.fail("loaded")))
        monkeypatch.setattr(sys, "argv", ["pipeline", "--file", str(path), "--out", str(out), *(["--cascade"] if settings else [])])
        cli.main()
        return capsys.readouterr().out, json.loads(out.read_text())

    return run


def numbers(printed: str, what: str) -> tuple[int, ...]:
    [line] = [line for line in printed.splitlines() if what + ":" in line]
    return tuple(int(n) for n in re.findall(r"\d+", line))


def test_end_to_end_with_a_vlm(pipeline, capsys):
    """All three steps ask. Logos on pages 1 to 3 are removed, the map kept, the logos on pages 4 to 6 are left unsure (confidence
    too low). For the map's caption and the drill holes it says something else than the logistic regression, so it doesn't decide:
    both are as without a cascade."""
    map_image = base64.b64encode(question().image).decode()

    def answer(r: Request) -> tuple:
        user = r.body["messages"][1]
        labels = r.body["format"]["properties"]["label"]["enum"]
        if "same" in labels:
            assert "images" not in user
            return 200, ollama(json.dumps({"label": "different" if "Sample" in user["content"] else "same", "confidence": 0.9}))
        if "1" in labels:
            assert user["images"] == [map_image]
            return 200, ollama('{"label": "2", "confidence": 0.9}')
        page = int(re.match(r"Page: (\d+) of 6", user["content"])[1])
        if user["images"] == [map_image]:
            return 200, ollama('{"label": "none", "confidence": 0.95}')
        return 200, ollama('{"label": "logo", "confidence": 0.9}' if page <= 3 else '{"label": "logo", "confidence": 0.4}')

    with fake_server(answer) as server:
        printed, doc = pipeline(Settings(vlm_enabled=True, vlm_url=server.url, vlm_timeout_s=5.0), capsys)
    assert [p["content_layer"] for p in doc["pictures"]] == ["furniture"] * 3 + ["body"] * 4
    assert "3 of 7 removed: 0 page headers / footers, 3 logos" in printed and "not sure, so kept: 3 (page 4, 5, 6)" in printed
    asked, solved, failed = numbers(printed, "local model")
    assert (asked, solved, failed) == (len(server.requests), 5, 0) == (10, 5, 0)
    assert doc["pictures"][6]["captions"] == [{"$ref": "#/texts/0"}]
    assert [[p["page_no"] for p in t["prov"]] for t in doc["tables"]] == [[1], [2], [4], [5], [6]]
    assert numbers(printed, "frontier model") == (0, 0, 0) and numbers(printed, "answers remembered from before") == (0,)
    assert all(SECRET_NAME.encode() not in r.raw and b"Secret" not in r.raw for r in server.requests)


def test_end_to_end_with_a_server_that_hangs(pipeline, capsys):
    plain_printed, plain = pipeline(None, capsys)
    with fake_server(lambda r: (200, ollama(), 60)) as server:
        printed, doc = pipeline(Settings(vlm_enabled=True, vlm_url=server.url, vlm_timeout_s=0.3), capsys)  # returns: exit code 0
    assert len(server.requests) == 3
    assert doc == plain
    assert numbers(printed, "local model") == (3, 0, 3) and "local model" not in plain_printed
    pictures = [line for line in printed.splitlines() if "Pictures:" in line or "so kept" in line]
    assert pictures == [line for line in plain_printed.splitlines() if "Pictures:" in line or "so kept" in line]
    assert "not sure, so kept: 7 (page 1, 2, 3, 4, 5, 6)" in printed


def test_end_to_end_without_a_server(pipeline, capsys):
    _, plain = pipeline(None, capsys)
    printed, doc = pipeline(Settings(vlm_enabled=True, vlm_url=f"http://127.0.0.1:{free_port()}"), capsys)
    assert doc == plain and numbers(printed, "local model") == (3, 0, 3)
