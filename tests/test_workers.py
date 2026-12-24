"""The workers' app and task, on a throwaway PostgreSQL and Redis: in this process, or with a Celery worker in a thread.

Every test runs with the logs of all libraries recorded, and quiet() checks at its end that they hold no password, path or report
text. A lease that has to be over is moved in SQL; only the heartbeat's own tests wait for a short one.
"""

import base64
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import kombu
import psycopg
import pytest
import redis
from celery import signals
from celery.contrib.testing.worker import start_worker

from src.config import Settings
from src.pipeline.steps import Models, clean
from src.storage import rows
from src.storage.store import Store
from src.workers import app as app_module
from src.workers import tasks
from src.workers.app import CONFIG, QUEUE, app, configure, queue_length, settings, worker_argv
from tests.test_cascade import fake_server
from tests.test_pipeline import CUT, WHOLE, report
from tests.test_pipeline import pdf as pdf  # noqa: PLC0414 - a fixture
from tests.test_storage import expire, items, row, snapshot, sql

pytest_plugins = "tests.services"

REPO = Path(__file__).resolve().parents[1]
FOLDER = "Secret Mining Corp"
REPORT_TEXT = ("Property map", "Drill holes", "DH-1")
OPERATIONAL = (kombu.exceptions.OperationalError, redis.RedisError)  # Redis can't be reached
TASK = app.tasks["src.workers.ingest_document"]


# ---------- helpers ----------


@pytest.fixture(autouse=True)
def quiet(caplog, monkeypatch, request):
    """No test may log a secret. Also puts back the settings of the app."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(app_module, "_settings", None)
    yield
    formatter = logging.Formatter("%(name)s %(message)s")
    text = "\n".join(formatter.format(r) for r in caplog.get_records("call"))
    secrets = [FOLDER, *REPORT_TEXT, "postgresql://"]
    for name in ("postgres", "redis_server"):
        if name in request.fixturenames:
            secrets.append(request.getfixturevalue(name).password)
    assert not [s for s in secrets if s in text]


@pytest.fixture
def ready(database_url, redis_url) -> Settings:
    """Configured, with the tables in the database, and without a cascade."""
    with Store(database_url) as store:
        store.init()
    return configure(Settings(database_url=database_url, redis_url=redis_url, vlm_enabled=False))


@pytest.fixture
def fast(monkeypatch):
    """Short waits between two tries."""
    monkeypatch.setattr(tasks, "BASE_S", 0.02)
    monkeypatch.setattr(tasks, "CAP_S", 0.1)


@pytest.fixture
def folder(tmp_path) -> Path:
    path = tmp_path / FOLDER
    path.mkdir()
    return path


@pytest.fixture
def sent(monkeypatch) -> list[tuple]:
    """Messages are written down here as (id, countdown), not sent."""
    found = []
    monkeypatch.setattr(TASK, "apply_async", lambda args, countdown=None, **_: found.append((args[0], countdown)))
    return found


def add(ready: Settings, folder: Path, data: bytes | None = None, name: str = "report.json") -> int:
    data = json.dumps(report()).encode() if data is None else data
    (folder / name).write_bytes(data)
    with Store(ready.database_url) as store:
        return store.add_document(str(folder / name), hashlib.sha256(data).hexdigest())[0]


def counted_clean(monkeypatch, before=lambda n: None) -> list[int]:
    """Counts the calls of clean(). before(n) runs at the start of call n, from 1."""
    calls = []

    def fake(*args):
        calls.append(len(calls) + 1)
        before(calls[-1])
        return clean(*args)

    monkeypatch.setattr(tasks, "clean", fake)
    return calls


def terminate(url: str) -> int:
    """Ends every other connection to this database."""
    query = "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
    return len(sql(url, query))


def expected_rows(document_id: int) -> dict[str, list[tuple]]:
    """The rows of the cleaned report, as items() reads them."""
    doc, _ = clean(report(), Models.load())
    order = rows.positions(doc)
    found = {"texts": rows.text_rows, "pictures": rows.picture_rows, "tables": rows.table_rows}
    return {table: sorted((document_id, *r) for r in make(doc, order)) for table, make in found.items()}


def wait_for(condition, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.02)


def heartbeats() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("heartbeat-")]


@contextmanager
def worker():
    """A real worker in a thread. Celery would replace the root logger's handlers, and with them caplog's."""

    def leave_logging_alone(**_):
        pass

    signals.setup_logging.connect(leave_logging_alone)
    try:
        with start_worker(app, perform_ping_check=False, shutdown_timeout=30):
            yield
    finally:
        signals.setup_logging.disconnect(leave_logging_alone)


# ---------- the app ----------


def test_config():
    for key, value in CONFIG.items():
        assert app.conf[key] == value, key
    assert CONFIG["task_acks_late"] and CONFIG["task_reject_on_worker_lost"] and CONFIG["task_ignore_result"]
    assert CONFIG["worker_prefetch_multiplier"] == 1 and CONFIG["accept_content"] == ["json"]
    assert CONFIG["task_serializer"] == CONFIG["result_serializer"] == CONFIG["event_serializer"] == "json"
    assert CONFIG["task_default_queue"] == QUEUE == "documents" and CONFIG["task_time_limit"] == 7200
    assert CONFIG["worker_cancel_long_running_tasks_on_connection_loss"] is False
    assert CONFIG["broker_connection_retry_on_startup"] is True
    assert app.conf.result_backend is None
    [beat] = CONFIG["beat_schedule"].values()
    assert beat["task"] in app.tasks and beat["schedule"] == 60


def test_configure():
    with pytest.raises(RuntimeError):
        settings()
    url, db = "redis://:pass-r@127.0.0.1:1/0", "postgresql://u:pass-d@127.0.0.1:1/x"
    with pytest.raises(SystemExit, match="^REDIS_URL is not set") as error:
        configure(Settings(database_url=db))
    assert "pass-d" not in str(error.value)
    with pytest.raises(SystemExit, match="^DATABASE_URL is not set") as error:
        configure(Settings(redis_url=url))
    assert "pass-r" not in str(error.value)
    with pytest.raises(RuntimeError):  # a failed configure() leaves nothing behind
        settings()

    given = Settings(database_url=db, redis_url=url)
    assert configure(given) is given and settings() is given
    assert "pass-" not in repr(settings()) and "127.0.0.1" not in repr(settings())
    assert app.conf.broker_url == url and app.conf.broker_transport_options == {"visibility_timeout": 3600}
    configure(replace(given, lease_s=2000.0))
    assert app.conf.broker_transport_options == {"visibility_timeout": 8000}


def test_worker_argv():
    assert worker_argv() == ["worker", "--loglevel", "INFO"]
    assert worker_argv(3) == ["worker", "--loglevel", "INFO", "--concurrency", "3"]
    argv = worker_argv(beat=True)
    assert argv[3:5] == ["--beat", "--schedule"] and not Path(argv[5]).is_relative_to(REPO)


def test_import_reads_no_env_file_and_connects_to_nothing():
    code = """
import sys
def hook(event, args):
    if event in ("socket.connect", "socket.getaddrinfo") or event == "open" and str(args[0]).endswith(".env"):
        print("BAD", event); sys.stdout.flush()
sys.addaudithook(hook)
import src.workers.app, src.workers.tasks
print("imported")
"""
    env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "REDIS_URL")}
    done = subprocess.run([sys.executable, "-c", code], check=False, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert done.stdout.split() == ["imported"], done.stderr


def test_backoff():
    for n in (*range(12), 5000):
        longest = min(60, 2**n)
        waits = [tasks.backoff(n) for _ in range(1000)]
        assert 0 < longest / 2 <= min(waits) and max(waits) <= longest
        assert max(waits) - min(waits) > longest / 4  # random


# ---------- one document ----------


def test_ingest_done_then_skipped(ready, folder, caplog):
    document_id = add(ready, folder)
    assert tasks.ingest(document_id, ready, "w") == "done"
    assert row(ready.database_url, document_id) == ("done", 1, 1, None)
    found = items(ready.database_url, document_id)
    assert found == expected_rows(document_id) and all(found.values())
    for pattern in ("claimed, attempt 1", r"clean \d+\.\d s", r"stored \d+\.\d s", r"done \d+\.\d s"):
        assert re.search(f"document {document_id}: {pattern}", caplog.text)

    before = snapshot(ready.database_url, document_id)
    assert tasks.ingest(document_id, ready, "w") == "skipped"
    assert snapshot(ready.database_url, document_id) == before
    assert tasks.ingest(999, ready, "w") == "skipped"
    assert heartbeats() == []


@pytest.mark.parametrize("name, used", [("report.pdf", True), ("another.pdf", False)])
def test_the_pdf_next_to_the_json(ready, folder, pdf, caplog, name, used):
    """Only the one with the same name. Its path isn't logged: quiet() checks that."""
    (folder / name).write_bytes(b"")
    document_id = add(ready, folder, json.dumps(report(CUT)).encode())
    assert tasks.ingest(document_id, ready, "w") == "done"
    texts = [r[0] for r in sql(ready.database_url, "SELECT text FROM texts WHERE document_id = %s", (document_id,))]
    captions = [r[0] for r in sql(ready.database_url, "SELECT caption FROM pictures WHERE document_id = %s", (document_id,))]
    assert (texts.count(WHOLE), WHOLE in captions, CUT in texts) == (int(used), used, True)
    assert ("1 captions from the PDF" in caplog.text) is used


def test_a_checkpoint_is_not_cleaned_again(ready, folder, monkeypatch):
    document_id = add(ready, folder)
    with Store(ready.database_url) as store:
        store.save_cleaned(store.claim(document_id, "crashed", 60, 3), *clean(report(), Models.load()))
    expire(ready.database_url, document_id)
    (folder / "report.json").unlink()  # not needed any more
    calls = counted_clean(monkeypatch)
    assert tasks.ingest(document_id, ready, "w") == "done"
    assert calls == [] and items(ready.database_url, document_id) == expected_rows(document_id)
    assert row(ready.database_url, document_id)[:2] == ("done", 2)


@pytest.mark.parametrize("data, message", [
    (b"%PDF-1.7 \xff\xfe", "not JSON"),
    (b'{"schema_name": "DoclingDocument"', "not JSON"),
    (b"[" * 200_000, "not JSON"),
    (b'["Property map"]', "not a DoclingDocument"),
    (b'{"schema_name": "Other"}', "not a DoclingDocument"),
    (None, "changed"),
])  # fmt: skip
def test_bad_input_fails_at_once(ready, folder, sent, data, message):
    document_id = add(ready, folder, data)
    if data is None:
        (folder / "report.json").write_text(json.dumps(report("Another caption")))
    assert TASK.apply((document_id,)).result == "failed"
    status, attempts, _, error = row(ready.database_url, document_id)
    assert (status, attempts) == ("failed", 1) and message in error and FOLDER not in error
    assert sent == []


def test_missing_file_is_tried_until_the_attempts_are_over(ready, folder, sent):
    document_id = add(ready, folder)
    (folder / "report.json").unlink()
    for attempt in (1, 2, 3):
        assert TASK.apply((document_id,)).result == "retry"
        status, attempts, _, error = row(ready.database_url, document_id)
        assert (status, attempts) == ("queued", attempt)
        assert error.startswith("FileNotFoundError at ") and FOLDER not in error
        assert len(sent) == attempt and sent[-1][0] == document_id and 2**attempt / 2 <= sent[-1][1] <= 2**attempt
    assert TASK.apply((document_id,)).result == "skipped"
    assert row(ready.database_url, document_id)[0] == "failed" and len(sent) == 3


@pytest.mark.parametrize("kind", [KeyError, SystemExit])
def test_unexpected_exception_is_an_ordinary_failure(ready, folder, sent, monkeypatch, kind):
    def fail(n: int) -> None:
        if n == 1:
            raise kind("Property map: " + FOLDER)

    counted_clean(monkeypatch, fail)
    document_id = add(ready, folder)
    assert TASK.apply((document_id,)).result == "retry"
    status, attempts, _, error = row(ready.database_url, document_id)
    assert (status, attempts) == ("queued", 1) and [s[0] for s in sent] == [document_id]
    assert re.fullmatch(rf"{kind.__name__} at test_workers\.py:\d+", error)
    assert TASK.apply((document_id,)).result == "done"  # this process still works
    assert row(ready.database_url, document_id) == ("done", 2, 2, None)


def test_broken_setup_costs_no_attempt(ready, folder, monkeypatch):
    def load():
        raise SystemExit(f"trained model not found: /{FOLDER}/figures.json")

    monkeypatch.setattr(tasks, "_models", {})
    monkeypatch.setattr(Models, "load", load)
    document_id = add(ready, folder)
    with pytest.raises(tasks.SetupError) as error:
        tasks.ingest(document_id, ready, "w")
    assert FOLDER not in str(error.value) and error.value.__context__ is None
    assert isinstance(TASK.apply((document_id,)).result, tasks.SetupError)
    assert row(ready.database_url, document_id) == ("queued", 0, 0, None)


def test_models_are_loaded_once_per_process(monkeypatch):
    loaded = []
    monkeypatch.setattr(tasks, "_models", {})
    monkeypatch.setattr(Models, "load", lambda: loaded.append(1) or object())
    first = tasks.resources(Settings())
    assert tasks.resources(Settings()) is first and len(loaded) == 1
    monkeypatch.setattr(os, "getpid", lambda: -1)  # a forked child
    assert tasks.resources(Settings()) is not first and len(loaded) == 2


# ---------- leases and connections ----------


def test_lease_lost_during_clean(ready, folder, sent, monkeypatch):
    """B takes the document over while A is in clean(): A writes nothing."""
    document_id, before = add(ready, folder), {}

    def taken(n: int) -> None:
        expire(ready.database_url, document_id)
        with Store(ready.database_url) as store:
            store.save_cleaned(store.claim(document_id, "B", 60, 3), report("B's words"), {"by": "B"})
        before.update(snapshot(ready.database_url, document_id))

    counted_clean(monkeypatch, taken)
    assert TASK.apply((document_id,)).result == "lost"
    assert snapshot(ready.database_url, document_id) == before and sent == []
    assert row(ready.database_url, document_id)[:3] == ("running", 2, 2)


def test_lease_lost_before_an_exception_is_reported(ready, folder, sent, monkeypatch):
    document_id = add(ready, folder)

    def taken(n: int) -> None:
        expire(ready.database_url, document_id)
        with Store(ready.database_url) as store:
            assert store.claim(document_id, "B", 60, 3)
        raise KeyError("x")

    counted_clean(monkeypatch, taken)
    assert TASK.apply((document_id,)).result == "lost"
    assert row(ready.database_url, document_id) == ("running", 2, 2, None) and sent == []


@pytest.fixture
def short(ready, folder, fast):
    """A document that is claimed for 0.9 s: the settings, the claim, and a function that reads lease_until."""
    short = replace(ready, lease_s=0.9)
    document_id = add(ready, folder)
    with Store(ready.database_url) as store:
        claim = store.claim(document_id, "w", short.lease_s, 3)
    return short, claim, lambda: sql(ready.database_url, "SELECT lease_until FROM documents WHERE id = %s", (document_id,))[0][0]


def test_heartbeat_renews_and_stops(short):
    settings, claim, lease_until = short
    first = lease_until()
    with tasks.Heartbeat(settings, claim) as heartbeat:
        wait_for(lambda: lease_until() > first)
        time.sleep(1.2)  # longer than the lease
        with Store(settings.database_url) as store:
            assert store.claim(claim.document_id, "B", 60, 3) is None
        assert not heartbeat.lost.is_set() and len(heartbeats()) == 1
    assert heartbeats() == [] and not heartbeat.lost.is_set()


def test_heartbeat_survives_a_killed_connection(short):
    settings, claim, lease_until = short
    with tasks.Heartbeat(settings, claim) as heartbeat:
        first = lease_until()
        wait_for(lambda: lease_until() > first)
        assert terminate(settings.database_url) == 1
        killed = lease_until()
        wait_for(lambda: lease_until() > killed)
        assert not heartbeat.lost.is_set()
    assert heartbeats() == []


def test_heartbeat_says_when_someone_else_has_the_document(short):
    settings, claim, _ = short
    with tasks.Heartbeat(settings, claim) as heartbeat:
        expire(settings.database_url, claim.document_id)
        with Store(settings.database_url) as store:
            assert store.claim(claim.document_id, "B", 60, 3)
        assert heartbeat.lost.wait(10)
        wait_for(lambda: heartbeats() == [])


def test_heartbeat_says_when_the_database_stays_away(short, postgres):
    settings, claim, _ = short
    with tasks.Heartbeat(settings, claim) as heartbeat:
        postgres.stop()
        start = time.monotonic()
        assert heartbeat.lost.wait(10)
        assert time.monotonic() - start < 3
        wait_for(lambda: heartbeats() == [])


def test_database_stopped_before_the_claim(ready, folder, postgres, monkeypatch):
    document_id = add(ready, folder)
    retries = []

    def retry(exc, countdown, max_retries):
        retries.append((type(exc), countdown, max_retries))
        return exc

    monkeypatch.setattr(TASK, "retry", retry)
    postgres.stop()
    with pytest.raises(psycopg.OperationalError):
        tasks.ingest(document_id, ready, "w")
    for n in range(5):
        TASK.apply((document_id,), retries=n)
    assert [(kind, limit) for kind, _, limit in retries] == [(psycopg.OperationalError, tasks.MAX_RETRIES)] * 5
    assert all(2**n / 2 <= countdown <= 2**n for n, (_, countdown, _) in enumerate(retries))
    postgres.start()
    assert row(ready.database_url, document_id) == ("queued", 0, 0, None)


def store_with(monkeypatch, **methods) -> None:
    """tasks.Store, with some methods replaced."""
    monkeypatch.setattr(tasks, "Store", type("Store", (Store,), methods))


def test_lease_kept_when_the_connection_is_killed_after_the_checkpoint(ready, folder, fast, monkeypatch):
    document_id, killed = add(ready, folder), []

    def save_items(self, claim):
        if not killed:
            killed.append(terminate(ready.database_url))
        Store.save_items(self, claim)

    store_with(monkeypatch, save_items=save_items)
    calls = counted_clean(monkeypatch)
    assert tasks.ingest(document_id, ready, "w") == "done"
    assert killed and calls == [1]
    assert row(ready.database_url, document_id) == ("done", 1, 1, None)
    assert items(ready.database_url, document_id) == expected_rows(document_id)


def test_lease_kept_when_the_connection_breaks_during_clean(ready, folder, fast, monkeypatch):
    def broken(n: int) -> None:
        if n == 1:
            assert terminate(ready.database_url)
            raise psycopg.OperationalError("from PostgresAnswers")

    document_id, calls = add(ready, folder), counted_clean(monkeypatch, broken)
    assert tasks.ingest(document_id, ready, "w") == "done"
    assert calls == [1, 2] and row(ready.database_url, document_id) == ("done", 1, 1, None)


def test_connection_that_breaks_right_after_the_commit_is_done_not_lost(ready, folder, fast, monkeypatch):
    tries = []

    def save_items(self, claim):
        tries.append(1)
        Store.save_items(self, claim)
        raise psycopg.OperationalError("the answer didn't arrive")

    store_with(monkeypatch, save_items=save_items)
    document_id = add(ready, folder)
    assert tasks.ingest(document_id, ready, "w") == "done"
    assert len(tries) == 2 and row(ready.database_url, document_id) == ("done", 1, 1, None)


def test_lease_kept_when_the_connection_breaks_after_a_clean_longer_than_the_lease(ready, folder, fast, monkeypatch):
    """The time to try again counts from the failure, not from the start of the step."""
    document_id = add(ready, folder)
    calls = []

    def slow(*args):
        calls.append(1)
        if len(calls) == 1:
            time.sleep(1.2)
            raise psycopg.OperationalError("gone")
        return clean(*args)

    monkeypatch.setattr(tasks, "clean", slow)
    assert tasks.ingest(document_id, replace(ready, lease_s=0.9), "w") == "done"
    assert len(calls) == 2 and row(ready.database_url, document_id) == ("done", 1, 1, None)


def test_step_that_the_database_always_refuses_ends_as_a_failure(ready, folder, fast, monkeypatch):
    """The heartbeat gets through, so the lease alone would never end this."""

    def save_cleaned(self, *args):
        raise psycopg.errors.ProgramLimitExceeded("too large")

    store_with(monkeypatch, save_cleaned=save_cleaned)
    document_id = add(ready, folder)
    assert tasks.ingest(document_id, replace(ready, lease_s=0.9), "w") == "retry"
    status, attempts, _, error = row(ready.database_url, document_id)
    assert (status, attempts) == ("queued", 1) and error.startswith("ProgramLimitExceeded at ")


def test_database_stopped_for_longer_than_the_lease(ready, folder, fast, postgres, monkeypatch):
    document_id = add(ready, folder)
    counted_clean(monkeypatch, lambda n: postgres.stop())
    assert tasks.ingest(document_id, replace(ready, lease_s=0.9), "w") == "lost"
    postgres.start()
    with Store(ready.database_url) as store:
        wait_for(lambda: store.waiting(3) == [document_id])


# ---------- the cascade ----------


def test_cascade_asks_nothing_twice(ready, folder, monkeypatch, caplog):
    models = Models.load()
    never = replace(models.figures, min_conf={c: 1.1 for c in models.figures.min_conf}, keep_below=0.0)
    monkeypatch.setattr(tasks, "_models", {os.getpid(): replace(models, figures=never)})  # not sure about any picture
    reply = {"message": {"content": json.dumps({"label": "logo", "confidence": 0.9})}, "done_reason": "stop"}
    summary = "SELECT summary FROM cleaned_documents WHERE document_id = %s"
    with fake_server(lambda request: (200, json.dumps(reply).encode())) as server:
        asking = replace(ready, vlm_enabled=True, vlm_url=server.url)
        first = add(ready, folder)
        assert tasks.ingest(first, asking, "w") == "done"
        [(counts,)] = sql(ready.database_url, summary, (first,))
        assert (counts["asked_vlm"], counts["solved_vlm"], counts["remembered"]) == (7, 7, 0) and len(server.requests) == 7
        assert sql(ready.database_url, "SELECT tier, label, count(*) FROM model_answers GROUP BY 1, 2") == [("vlm", "logo", 7)]
        assert f"document {first}: asked_vlm 7" in caplog.text

        second = add(ready, folder, json.dumps({**report(), "name": "a copy"}).encode(), "copy.json")
        assert second != first and tasks.ingest(second, asking, "w") == "done"
        [(counts,)] = sql(ready.database_url, summary, (second,))
        assert (counts["asked_vlm"], counts["solved_vlm"], counts["remembered"]) == (0, 7, 7) and len(server.requests) == 7


# ---------- sending ----------


def test_document_files(folder):
    with pytest.raises(SystemExit) as error:
        tasks.document_files(folder)
    assert FOLDER not in str(error.value)
    with pytest.raises(SystemExit) as error:
        tasks.document_files(folder / "missing")
    assert FOLDER not in str(error.value)
    for name in ("b.json", "a.json", "c.pdf", "deep/d.json", "folder.json/e.json"):
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text("{}")
    assert tasks.document_files(folder) == [folder / "a.json", folder / "b.json"]
    assert tasks.document_files(folder / "b.json") == [folder / "b.json"]


def test_enqueue(ready, folder, redis_url):
    for i in range(3):
        (folder / f"{i}.json").write_text(json.dumps({"n": min(i, 1)}))  # the last two are the same document
    assert tasks.enqueue(folder / "0.json", ready) == (1, 0) and queue_length() == 1
    assert tasks.enqueue(folder, ready) == (1, 2) and queue_length() == 2
    assert tasks.enqueue(folder, ready) == (0, 3) and queue_length() == 2
    paths = sql(ready.database_url, "SELECT path FROM documents ORDER BY id")
    assert paths[0] == (str((folder / "0.json").resolve()),)
    with redis.Redis.from_url(redis_url) as client:
        messages = [json.loads(m) for m in client.lrange(QUEUE, 0, -1)]
    bodies = sorted(json.loads(base64.b64decode(m["body"]))[:2] for m in messages)
    ids = [i for (i,) in sql(ready.database_url, "SELECT id FROM documents ORDER BY id")]
    assert bodies == [[[i], {}] for i in ids] and FOLDER not in json.dumps(messages)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_enqueue_with_an_unreadable_file_sends_nothing(ready, folder):
    (folder / "a.json").write_text("{}")
    (folder / "b.json").write_text("[]")
    (folder / "b.json").chmod(0)
    with pytest.raises(SystemExit, match="file 2 of 2") as error:
        tasks.enqueue(folder, ready)
    assert FOLDER not in str(error.value) and error.value.__context__ is None
    assert queue_length() == 0 and sql(ready.database_url, "SELECT count(*) FROM documents") == [(0,)]


def test_recover(ready, folder, redis_url):
    waiting, running, crashed = (add(ready, folder, b"%d" % i, f"{i}.json") for i in range(3))
    with Store(ready.database_url) as store:
        for document_id in (running, crashed):
            store.claim(document_id, "w", 60, 3)
    expire(ready.database_url, crashed)
    assert tasks.recover(ready) == [waiting, crashed] and queue_length() == 2

    assert tasks.recover_documents() == 0 and queue_length() == 2  # there are messages: nothing is lost
    with redis.Redis.from_url(redis_url) as client:
        client.flushall()
    assert tasks.recover_documents() == 2 and queue_length() == 2


def test_retry_failed(ready, folder):
    document_id = add(ready, folder, b"[]")
    assert not tasks.retry_failed(document_id, ready) and not tasks.retry_failed(999, ready) and queue_length() == 0
    assert tasks.ingest(document_id, ready, "w") == "failed"
    assert tasks.retry_failed(document_id, ready) and queue_length() == 1
    assert row(ready.database_url, document_id)[:2] == ("queued", 0)


def test_stopped_redis_is_an_error_not_a_wait(ready, folder, redis_server):
    """The document stays in the database, for recover()."""
    (folder / "a.json").write_text("{}")
    redis_server.stop()
    start = time.monotonic()
    for call in (queue_length, lambda: tasks.enqueue(folder, ready)):
        with pytest.raises(OPERATIONAL) as error:
            call()
        assert redis_server.password not in str(error.value)
    assert time.monotonic() - start < 20
    redis_server.start()
    assert tasks.recover(ready) == [1]


# ---------- a real worker ----------


class Pickled:
    """Creates a file when it is unpickled."""

    def __init__(self, path: Path):
        self.path = path

    def __reduce__(self):
        return open, (str(self.path), "w")


def test_worker_takes_messages_but_no_pickle(ready, folder, tmp_path, caplog):
    (folder / "a.json").write_text(json.dumps(report()))
    with worker():
        with app.producer_or_acquire() as producer:
            body = ((1,), {"x": Pickled(tmp_path / "unpickled")}, {})
            headers = {"task": TASK.name, "id": "pickled", "lang": "py"}
            producer.publish(body, serializer="pickle", exchange="", routing_key=QUEUE, headers=headers)
        assert tasks.enqueue(folder, ready) == (1, 0)
        wait_for(lambda: row(ready.database_url, 1)[0] == "done")
    assert not (tmp_path / "unpickled").exists() and "pickle" in caplog.text
    assert items(ready.database_url, 1) == expected_rows(1) and queue_length() == 0
    assert re.search(r"document 1: done \d+\.\d s", caplog.text)


def test_worker_waits_for_a_stopped_database(ready, folder, fast, postgres, caplog):
    document_id = add(ready, folder)
    postgres.stop()
    with worker():
        tasks.send([document_id])
        wait_for(lambda: "retry: Retry in" in caplog.text)
        postgres.start()
        # The short waits of `fast` may be used up by now. Then the message is gone, and recover() is what brings it back.
        wait_for(lambda: queue_length() == 0)
        tasks.recover(ready)
        wait_for(lambda: row(ready.database_url, document_id)[0] == "done")
    assert row(ready.database_url, document_id) == ("done", 1, 1, None)


def test_worker_tries_a_missing_file_again(ready, folder, fast):
    """Through Redis, until the attempts are over."""
    document_id = add(ready, folder)
    (folder / "report.json").unlink()
    with worker():
        tasks.send([document_id])
        wait_for(lambda: row(ready.database_url, document_id)[0] == "failed")
    assert row(ready.database_url, document_id)[1] == 3


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_child_process_gets_the_settings(ready, folder, tmp_path, start_method):
    """fork is what Linux does, spawn what macOS does: there, the child starts as a new Python that nobody has configured."""
    code = f"""
import os, billiard
from src.config import Settings
from src.workers.app import app, configure, worker_argv
if __name__ == "__main__":
    billiard.set_start_method("{start_method}", force=True)
    configure(Settings.load(env=os.environ, env_file=None))
    app.worker_main(worker_argv(1))
"""
    document_id = add(ready, folder)
    tasks.send([document_id])
    env = {"PATH": os.environ["PATH"], "DATABASE_URL": ready.database_url, "REDIS_URL": ready.redis_url, "VLM_ENABLED": "false"}
    log = tmp_path / "worker.log"
    with log.open("wb") as out:
        process = subprocess.Popen([sys.executable, "-c", code], cwd=REPO, env=env, stdout=out, stderr=out, start_new_session=True)
    try:
        wait_for(lambda: row(ready.database_url, document_id)[0] != "queued", 60)
        process.terminate()
        assert process.wait(30) == 0
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    assert row(ready.database_url, document_id) == ("done", 1, 1, None), log.read_text()
    text = log.read_text()
    assert f"document {document_id}: done" in text
    for secret in (FOLDER, *REPORT_TEXT, urlsplit(ready.database_url).password, urlsplit(ready.redis_url).password):
        assert secret not in text


def test_password_in_the_urls(ready, postgres, redis_server):
    """quiet() looks for these: they must be the ones in use."""
    assert urlsplit(ready.database_url).password == postgres.password
    assert urlsplit(ready.redis_url).password == redis_server.password
