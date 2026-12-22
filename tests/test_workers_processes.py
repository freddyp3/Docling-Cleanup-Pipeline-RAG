"""Real Celery worker processes on a throwaway PostgreSQL and Redis: killed with -9, without Redis or the database, and recovered.

The workers run tests/workers_testapp.py, which can wait or crash at a step. The figure model there is unsure about every picture,
so all 7 of a document go to a fake VLM (a local HTTP server), and its requests show whether a question was asked twice.

A lease that has to be over is moved in SQL. Nothing sleeps for a fixed time: every wait polls for what it waits for, and ends
with an error and the workers' output. After every test, crew() checks that no process is left and no output holds a secret.
"""

from __future__ import annotations

import base64
import io
import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import redis
from PIL import Image

from src.cascade.cascade import Cascade
from src.config import Settings
from src.pipeline.steps import Models, clean
from src.storage import rows
from src.storage.store import Store
from src.workers import app as app_module
from src.workers import tasks
from src.workers.app import QUEUE, configure, queue_length
from tests.test_cascade import Request, all_unsure, fake_server
from tests.test_filtering_features import png_uri
from tests.test_pipeline import linked_report
from tests.test_storage import expire, items, row, sql

pytest_plugins = "tests.services"

REPO = Path(__file__).resolve().parents[1]
FOLDER = "Secret Mining Corp"
REPORT_TEXT = ("Property map", "Drill holes", "DH-1", "Geology", "Assays")
VLM_PASSWORD = "vlm-password-in-the-url"
PICTURES = 7  # in every document, all of them unsure
MAX_ATTEMPTS = 3
WAIT_S = 60
STOP_S = 20


# ---------- the fake VLM ----------


def answer(request: Request) -> tuple[int, bytes]:
    """The map is a figure, everything else a logo. The middle of the map's image is black, that of a logo white."""
    [image] = request.body["messages"][1]["images"]
    is_map = Image.open(io.BytesIO(base64.b64decode(image))).getpixel((30, 20)) == (0, 0, 0)
    content = json.dumps({"label": "none" if is_map else "logo", "confidence": 0.9})
    return 200, json.dumps({"message": {"content": content}, "done_reason": "stop"}).encode()


class Vlm:
    """answer(), but question number hang_on (from 1) waits until release is set."""

    def __init__(self) -> None:
        self.hang_on: int | None = None
        self.hangs, self.release = threading.Event(), threading.Event()
        self.requests: list[Request] = []
        self._numbers = itertools.count(1)

    def __call__(self, request: Request) -> tuple[int, bytes]:
        if next(self._numbers) == self.hang_on:
            self.hangs.set()
            self.release.wait(2 * WAIT_S)
        return answer(request)

    def asked(self) -> list[int]:
        """How often each question was asked, in the order of the first time."""
        return list(Counter(r.raw for r in self.requests).values())


@pytest.fixture
def vlm():
    vlm = Vlm()
    with fake_server(vlm) as server:
        vlm.requests = server.requests
        vlm.url = server.url.replace("http://", f"http://user:{VLM_PASSWORD}@")
        yield vlm
        vlm.release.set()


# ---------- workers ----------


class Worker:
    def __init__(self, env: dict[str, str], log: Path, concurrency: int):
        self.log = log
        command = [sys.executable, "-m", "tests.workers_testapp", str(concurrency), "-n", f"{log.stem}@test"]
        with log.open("wb") as out:
            self.process = subprocess.Popen(
                command, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True
            )

    @property
    def output(self) -> str:
        return self.log.read_text(errors="replace")

    def alive(self) -> bool:
        """Any process of the group. The parent is ours to reap; its children are reaped by the system, a moment after their end."""
        self.process.poll()
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:  # macOS: only ended processes are left, that nobody has reaped yet
            return True
        return True

    def kill(self) -> None:
        """The whole group at once, like a machine that loses its power."""
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # already gone; PermissionError: see alive()
            pass
        self.process.wait(STOP_S)

    def stop(self) -> bool:
        """TERM, then KILL. False if TERM wasn't enough, or the worker ended with an error."""
        code = 0
        if self.process.poll() is None:
            self.process.terminate()
            try:
                code = self.process.wait(STOP_S)
            except subprocess.TimeoutExpired:
                code = None
        self.kill()
        return code == 0


class Crew:
    """The documents, the workers, and what the test app wrote down."""

    def __init__(self, settings: Settings, tmp_path: Path):
        self.settings, self.workers = settings, []
        self.url = settings.database_url
        self.folder, self.markers, self._logs = tmp_path / FOLDER, tmp_path / "markers", tmp_path / "logs"
        for folder in (self.folder, self.markers, self._logs):
            folder.mkdir()
        self.docs: dict[int, dict] = {}

    def enqueue(self, n: int = 1, first: int = 1) -> list[int]:
        """n documents, with ids from first, which is the next free one. Each has images of its own size, so no two documents have a question in common."""
        for i in range(first, first + n):
            doc = {**linked_report(), "name": f"{FOLDER} {i}"}
            for p in doc["pictures"]:
                p["image"]["uri"] = png_uri(0.8 if p["self_ref"] == "#/pictures/6" else 0.3, (60 + i, 40))
            (self.folder / f"{i}.json").write_text(json.dumps(doc))
            self.docs[i] = doc
        # A folder again would skip an id for every document that is already known.
        targets = [self.folder] if first == 1 else [self.folder / f"{i}.json" for i in range(first, first + n)]
        assert sum(tasks.enqueue(t, self.settings)[0] for t in targets) == n
        assert [i for (i,) in sql(self.url, "SELECT id FROM documents ORDER BY id")] == list(self.docs)
        return list(self.docs)

    def launch(self, concurrency: int = 1, die: dict | None = None, hold: dict | None = None) -> Worker:
        """Starts a worker, without waiting for it."""
        s = self.settings
        env = {
            "PATH": os.environ["PATH"], "DATABASE_URL": s.database_url, "REDIS_URL": s.redis_url, "VLM_ENABLED": "true", "VLM_URL": s.vlm_url,
            "VLM_TIMEOUT_S": str(s.vlm_timeout_s), "LEASE_S": str(s.lease_s), "MAX_ATTEMPTS": str(s.max_attempts),
            "WORKERS_TEST_PLAN": json.dumps({"marker_dir": str(self.markers), "die": die or {}, "hold": hold or {}}),
        }  # fmt: skip
        self.workers.append(Worker(env, self._logs / f"w{len(self.workers) + 1}.log", concurrency))
        return self.workers[-1]

    def start(self, *args, **kwargs) -> Worker:
        worker = self.launch(*args, **kwargs)
        self.wait_ready(worker)
        return worker

    def wait_ready(self, worker: Worker) -> None:
        self.wait(lambda: f"{worker.log.stem}@test ready." in worker.output, "the worker to be ready")

    def wait(self, condition: Callable[[], object], what: str, seconds: float = WAIT_S) -> None:
        deadline = time.monotonic() + seconds
        while not condition():
            if time.monotonic() > deadline:
                outputs = "\n".join(f"--- {w.log.name}\n{w.output[-6000:]}" for w in self.workers)
                pytest.fail(f"waited {seconds} s for {what}\n{outputs}")
            time.sleep(0.05)

    def marks(self, step: str) -> list[tuple[int, int | None]]:
        """(pid, document id) for every time a process reached this step."""
        file = self.markers / step
        lines = file.read_text().splitlines() if file.exists() else []
        return [(int(pid), None if i == "None" else int(i)) for pid, i in map(str.split, lines)]

    def release(self, step: str) -> None:
        (self.markers / f"release-{step}").touch()

    def said(self, text: str) -> int:
        return sum(w.output.count(text) for w in self.workers)

    def status(self, document_id: int) -> str:
        return row(self.url, document_id)[0]

    def owner(self, document_id: int) -> int:
        """The pid of the process that holds the document."""
        [(owner,)] = sql(self.url, "SELECT lease_owner FROM documents WHERE id = %s", (document_id,))
        return int(owner.rpartition(":")[2])

    def unacked(self) -> int:
        """Messages that a worker has taken and not acknowledged."""
        with redis.Redis.from_url(self.settings.redis_url) as client:
            return client.hlen("unacked")

    def wait_done(self, *ids: int) -> None:
        self.wait(lambda: all(self.status(i) in ("done", "failed") for i in ids), f"documents {ids} to be finished")

    def check(self, document_id: int, attempts: int) -> None:
        """Done after this many attempts, with the rows of an undisturbed run."""
        assert row(self.url, document_id) == ("done", attempts, attempts, None)
        assert items(self.url, document_id) == reference(document_id, self.docs[document_id])


def reference(document_id: int, doc: dict) -> dict[str, list[tuple]]:
    """The rows that clean() gives in this process, with the same models and answers, as items() reads them."""
    models = Models.load()
    with fake_server(answer) as server:
        cascade = Cascade.from_settings(Settings(vlm_enabled=True, vlm_url=server.url))
        cleaned, summary = clean(doc, replace(models, figures=all_unsure(models).figures), cascade)
    assert (summary["asked_vlm"], summary["solved_vlm"], summary["removed_logo"]) == (PICTURES, PICTURES, PICTURES - 1)
    order = rows.positions(cleaned)
    found = {"texts": rows.text_rows, "pictures": rows.picture_rows, "tables": rows.table_rows}
    return {table: sorted((document_id, *r) for r in make(cleaned, order)) for table, make in found.items()}


@pytest.fixture
def crew(database_url, redis_url, postgres, redis_server, vlm, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "_settings", None)
    with Store(database_url) as store:
        store.init()
    settings = Settings(
        database_url=database_url, redis_url=redis_url, vlm_enabled=True, vlm_url=vlm.url, vlm_timeout_s=2 * WAIT_S, lease_s=300, max_attempts=MAX_ATTEMPTS
    )
    crew = Crew(configure(settings), tmp_path)
    try:
        yield crew
    finally:
        stopped = [worker.stop() for worker in crew.workers]
    assert all(stopped)
    for worker in crew.workers:
        crew.wait(lambda worker=worker: not worker.alive(), "the worker's processes to be gone", STOP_S)
        assert "redis://:**@127.0.0.1" in worker.output  # the banner: this is the output, and Celery hides the password
        for secret in (postgres.password, redis_server.password, VLM_PASSWORD, "postgresql://", FOLDER, *REPORT_TEXT):
            assert secret not in worker.output


# ---------- undisturbed ----------


def test_five_documents_on_two_processes(crew, vlm):
    """Document 1 is held until the others are done, so both processes work."""
    ids = crew.enqueue(5)
    worker = crew.start(2, hold={"clean": [1]})
    crew.wait_done(*ids[1:])
    assert crew.status(1) == "running"
    crew.release("clean")
    crew.wait_done(1)
    for i in ids:
        crew.check(i, attempts=1)
    assert vlm.asked() == [1] * 5 * PICTURES
    loaded = [pid for pid, _ in crew.marks("models")]
    assert len(loaded) == len(set(loaded)) == 2 and worker.process.pid not in loaded
    assert {pid for pid, _ in crew.marks("clean")} == set(loaded) and len(crew.marks("clean")) == 5


def test_the_same_message_20_times_on_three_workers(crew, vlm):
    """The document is held until every worker has had a message for it, so copies arrive while it runs, and maybe after it."""
    crew.enqueue()
    tasks.send([1] * 19)
    workers = [crew.launch(hold={"clean": [1]}) for _ in range(3)]
    crew.wait(lambda: all("document 1: " in w.output for w in workers), "a message on every worker")
    crew.release("clean")
    crew.wait(lambda: crew.said("document 1: skipped") == 19, "19 messages to be skipped")
    crew.wait_done(1)
    crew.wait(lambda: queue_length() == crew.unacked() == 0, "every message to be acknowledged")
    crew.check(1, attempts=1)
    assert len(crew.marks("clean")) == len(crew.marks("in_store")) == 1 and vlm.asked() == [1] * PICTURES


# ---------- kill -9 ----------


def check_questions(vlm: Vlm, unanswered: int | None) -> None:
    """Every question was asked once, except the one that the killed process had no answer to yet."""
    assert vlm.asked() == [2 if n == unanswered else 1 for n in range(1, PICTURES + 1)]


def running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("step", ["clean", "after_checkpoint", "in_store"])
def test_killed_child(crew, vlm, step):
    """The message comes back at once, but the lease of the dead process still holds. recover() sends it again after that."""
    if step == "clean":
        vlm.hang_on = 4
    crew.enqueue()
    crew.start(hold={} if step == "clean" else {step: [1]})
    crew.wait(vlm.hangs.is_set if step == "clean" else lambda: crew.marks(step), f"the step {step}")
    victim = crew.owner(1)
    assert crew.marks("clean") == [(victim, 1)]
    assert sql(crew.url, "SELECT count(*) FROM model_answers") == [(3 if step == "clean" else PICTURES,)]
    os.kill(victim, signal.SIGKILL)
    crew.wait(lambda: crew.said("document 1: skipped") == 1, "the message to come back")
    assert row(crew.url, 1) == ("running", 1, 1, None) and not any(items(crew.url, 1).values())  # nothing half written
    crew.release(step)

    expire(crew.url, 1)
    assert tasks.recover(crew.settings) == [1]
    crew.wait_done(1)
    crew.check(1, attempts=2)
    check_questions(vlm, unanswered=4 if step == "clean" else None)
    assert len(crew.marks("clean")) == (2 if step == "clean" else 1)  # a checkpoint isn't cleaned again


def test_killed_worker(crew, vlm):
    """Parent and child at once: nobody gives the message back."""
    vlm.hang_on = 4
    crew.enqueue()
    first = crew.start()
    crew.wait(vlm.hangs.is_set, "question 4")
    first.kill()
    assert row(crew.url, 1) == ("running", 1, 1, None) and queue_length() == 0 and crew.unacked() == 1

    crew.start()
    expire(crew.url, 1)
    assert tasks.recover(crew.settings) == [1]
    crew.wait_done(1)
    crew.check(1, attempts=2)
    check_questions(vlm, unanswered=4)


def test_poison_document_fails_and_the_others_finish(crew, vlm):
    ids, poison = crew.enqueue(4), 2
    crew.start(2, die={"clean": [poison]})
    good = [i for i in ids if i != poison]
    crew.wait_done(*good)

    def victims() -> list[int]:
        return [pid for pid, i in crew.marks("clean") if i == poison]

    kills = 0
    while crew.status(poison) != "failed":
        kills += 1
        assert kills <= MAX_ATTEMPTS
        crew.wait(lambda n=kills: len(victims()) == n and not running(victims()[-1]), f"crash {kills}")
        expire(crew.url, poison)
        tasks.recover(crew.settings)
        crew.wait(lambda n=kills: crew.status(poison) == "failed" or len(victims()) > n, "the next try, or the end")
    assert len(victims()) == len(set(victims())) == kills == MAX_ATTEMPTS
    status, attempts, claims, error = row(crew.url, poison)
    assert (status, attempts, claims) == ("failed", MAX_ATTEMPTS, MAX_ATTEMPTS) and "worker stopped without a message" in error
    assert not any(items(crew.url, poison).values())
    for i in good:
        crew.check(i, attempts=1)
    assert vlm.asked() == [1] * len(good) * PICTURES


# ---------- Redis and PostgreSQL go away ----------


def test_redis_loses_every_message(crew, vlm):
    ids = crew.enqueue(3)
    with redis.Redis.from_url(crew.settings.redis_url) as client:
        assert client.llen(QUEUE) == 3
        client.flushall()
    crew.start(2)
    assert [crew.status(i) for i in ids] == ["queued"] * 3
    assert tasks.recover(crew.settings) == ids
    crew.wait_done(*ids)
    for i in ids:
        crew.check(i, attempts=1)
    assert vlm.asked() == [1] * 3 * PICTURES


def test_database_stops_during_a_document(crew, vlm, postgres):
    """The answer to question 4 can't be saved, so it is asked again. The lease is renewed every 3 s: the database is away until both
    the document and the heartbeat have noticed, and back before the lease of 9 s is over."""
    crew.settings = replace(crew.settings, lease_s=9)
    vlm.hang_on = 4
    crew.enqueue()
    crew.start()
    crew.wait(vlm.hangs.is_set, "question 4")
    postgres.stop()
    vlm.release.set()
    crew.wait(lambda: crew.said("no database connection") and crew.said("lease not renewed"), "both to notice", 8)
    postgres.start()
    crew.wait_done(1)
    crew.check(1, attempts=1)
    check_questions(vlm, unanswered=4)


def test_database_is_away_when_the_message_arrives(crew, vlm, postgres):
    crew.enqueue()
    postgres.stop()
    crew.start()
    crew.wait(lambda: crew.said("retry: Retry in") >= 2, "two tries")
    assert crew.marks("clean") == []
    postgres.start()
    crew.wait_done(1)
    crew.check(1, attempts=1)  # one claim in all: the waiting used up no attempt
    assert vlm.asked() == [1] * PICTURES


def test_worker_starts_before_redis(crew, vlm, redis_server):
    redis_server.stop()
    worker = crew.launch()
    crew.wait(lambda: "Cannot connect to redis://" in worker.output, "a failed connection")
    redis_server.start()
    crew.wait_ready(worker)
    crew.enqueue()
    crew.wait_done(1)
    crew.check(1, attempts=1)
    assert vlm.asked() == [1] * PICTURES


def test_redis_restarts_during_a_document(crew, vlm, redis_server):
    """Twice, and each time one of the two processes is free: that is when a worker without src/workers/transport.py stops. The
    restarted Redis is empty, so the acknowledgement of the running document goes nowhere."""
    worker = crew.launch(2, hold={"clean": [1], "after_checkpoint": [2]})
    crew.wait_ready(worker)
    for document_id, step in ((1, "clean"), (2, "after_checkpoint")):
        crew.enqueue(first=document_id)
        crew.wait(lambda step=step, i=document_id: i in [d for _, d in crew.marks(step)], f"document {document_id} to be held")
        redis_server.stop()
        crew.wait(lambda n=document_id: worker.output.count("Connection to broker lost") >= n, "the worker to notice")
        redis_server.start()
        crew.wait(lambda n=document_id: worker.output.count("Connected to redis://") > n, "a new connection")
        crew.release(step)
        crew.wait_done(document_id)
        crew.check(document_id, attempts=1)
    crew.enqueue(first=3)  # it still takes documents
    crew.wait_done(3)
    crew.check(3, attempts=1)
    assert worker.process.poll() is None and "Unrecoverable" not in worker.output
    assert vlm.asked() == [1] * 3 * PICTURES


# ---------- a normal stop ----------


def test_sigterm_finishes_the_document(crew, vlm):
    vlm.hang_on = 4
    crew.enqueue()
    worker = crew.start()
    crew.wait(vlm.hangs.is_set, "question 4")
    worker.process.terminate()  # only the parent
    crew.wait(lambda: "Warm shutdown" in worker.output, "the shutdown to begin")
    assert crew.status(1) == "running"
    vlm.release.set()
    assert worker.process.wait(STOP_S) == 0
    crew.check(1, attempts=1)
    assert vlm.asked() == [1] * PICTURES and queue_length() == crew.unacked() == 0
