"""The work on one document: claim -> clean -> checkpoint -> rows, and the functions that send documents to the workers.

A message may arrive twice, late, or never, and a worker may die at any point. So the database decides, not the message: claim()
gives a document to one worker at a time, every step can be repeated with the same result, and what has no message any more is
sent again by recover().

- A bad input fails at once. Any other error gives the document back, and it is tried again until it has no attempts left.
- A lost database connection is no failure of the document: the same step runs again on a new connection, while the lease lasts.
- A lost lease means that another worker has the document: the result is thrown away.

Logs and stored errors name the document by its id. They never show its path (it may name a company), its text, or the message
of an unexpected exception (it may quote the text).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Self, TypeVar

import psycopg

from src.cascade.cascade import COUNTS, Cascade
from src.config import Settings
from src.pipeline.steps import Models, clean
from src.storage.store import Claim, LostLease, PostgresAnswers, Store

from .app import app, queue_length, settings

# Waiting before the next try: see backoff(). MAX_RETRIES: of a message, while the database can't be reached.
BASE_S = 1
CAP_S = 60
MAX_RETRIES = 8
JOIN_S = 30  # the longest wait for a heartbeat that hangs in a dead connection; its thread ends by itself later

T = TypeVar("T")
log = logging.getLogger("src.workers")
_models: dict[int, Models] = {}  # by process id


class BadInput(Exception):
    """The file is not what it should be, and trying again won't change that. The message is stored, so it names no path."""


class SetupError(Exception):
    """This worker can't work on any document."""


def backoff(n: int) -> float:
    """Seconds to wait before try n + 1: doubles up to CAP_S, half of it random, so that many workers don't come back at once."""
    longest = min(CAP_S, BASE_S * 2 ** min(n, 30))
    return longest / 2 + random.uniform(0, longest / 2)


# ---------- one document ----------


class Heartbeat:
    """Renews the lease in a thread, on its own connection, for as long as the block runs.

    lost is set when the document belongs to someone else, or when no renewal worked for a whole lease."""

    def __init__(self, settings: Settings, claim: Claim) -> None:
        self.lost = threading.Event()
        self._settings, self._claim = settings, claim
        self._stop = threading.Event()
        self._renewed = time.monotonic()
        self._thread = threading.Thread(target=self._run, name=f"heartbeat-{claim.document_id}", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(JOIN_S)

    def _run(self) -> None:
        lease_s, store, failures = self._settings.lease_s, None, 0
        wait = lease_s / 3
        try:
            while not self._stop.wait(wait):
                start = time.monotonic()
                try:
                    if store is None:
                        store = Store(self._settings.need("database_url"))
                    store.renew(self._claim, lease_s)
                except LostLease:
                    self.lost.set()
                    return
                except Exception as error:  # noqa: BLE001 - whatever it is, this thread must live to say that the lease is over
                    if store is not None:
                        store.close()
                        store = None
                    left = self._renewed + lease_s - time.monotonic()
                    if left <= 0:
                        self.lost.set()
                        return
                    log.warning("document %s: lease not renewed (%s), trying again", self._claim.document_id, type(error).__name__)
                    wait = min(backoff(failures), left)
                    failures += 1
                else:
                    self._renewed, wait, failures = start, lease_s / 3, 0
        finally:
            if store is not None:
                store.close()


class Steps:
    """Runs the steps of a claimed document, each with a Store that works."""

    def __init__(self, store: Store, settings: Settings, claim: Claim, heartbeat: Heartbeat) -> None:
        self._store: Store | None = store
        self._settings, self._claim, self._heartbeat = settings, claim, heartbeat

    def run(self, step: Callable[[Store], T]) -> T:
        """After a lost connection the step runs again on a new one, until the lease is lost. At most for the length of a lease
        after the first failure (the step itself may take longer than that): the database can also refuse the same step again
        and again while the heartbeat gets through."""
        end = None
        failures = 0
        while True:
            if self._heartbeat.lost.is_set():
                raise LostLease(f"document {self._claim.document_id}")
            try:
                if self._store is None:
                    self._store = Store(self._settings.need("database_url"))
                return step(self._store)
            except psycopg.OperationalError:
                self.close()
                end = end or time.monotonic() + self._settings.lease_s
                if time.monotonic() >= end:
                    raise
            log.warning("document %s: no database connection, trying the same step again", self._claim.document_id)
            self._heartbeat.lost.wait(backoff(failures))
            failures += 1

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None


def resources(settings: Settings) -> Models:
    """The trained models, loaded once per process, by its first task. SetupError if that fails.

    settings: not needed by the models, but part of what a process works with."""
    pid = os.getpid()
    if pid not in _models:
        failed = None
        try:
            _models[pid] = Models.load()
        except (Exception, SystemExit) as error:  # noqa: BLE001 - its text names paths
            failed = type(error).__name__
        if failed:
            raise SetupError(f"the trained models can't be loaded ({failed}): check the folder models/")
    return _models[pid]


def ingest(document_id: int, settings: Settings, worker: str) -> str:
    """The work without Celery: done, skipped (someone else has it, or it is finished), lost (the lease), failed, or retry (it is
    queued again and needs a new message). OperationalError only before the claim: then nothing has happened yet."""
    return _ingest(document_id, settings, worker)[0]


def _ingest(document_id: int, settings: Settings, worker: str) -> tuple[str, int]:
    """What ingest() returns, and the number of the attempt (0 without a claim)."""
    start = time.perf_counter()
    models = resources(settings)  # before the claim, so that a broken setup costs no document an attempt
    store = Store(settings.need("database_url"))
    try:
        claim = store.claim(document_id, worker, settings.lease_s, settings.max_attempts)
    except BaseException:
        store.close()
        raise
    if claim is None:
        store.close()
        log.info("document %s: skipped", document_id)
        return "skipped", 0
    log.info("document %s: claimed, attempt %d", document_id, claim.attempt)
    with Heartbeat(settings, claim) as heartbeat:
        steps = Steps(store, settings, claim, heartbeat)
        try:
            result = _claimed(claim, settings, models, steps)
        finally:
            steps.close()
    log.info("document %s: %s %.1f s", document_id, result, time.perf_counter() - start)
    return result, claim.attempt


def _claimed(claim: Claim, settings: Settings, models: Models, steps: Steps) -> str:
    try:
        if steps.run(lambda store: store.load_cleaned(claim.document_id)) is None:
            _checkpoint(claim, settings, models, steps)
        start = time.perf_counter()
        steps.run(lambda store: _save_items(store, claim, settings))
        log.info("document %s: stored %.1f s", claim.document_id, time.perf_counter() - start)
        return "done"
    except LostLease:
        return "lost"
    except BadInput as error:
        message, retry = str(error), False
    except (Exception, SystemExit) as error:  # noqa: BLE001 - library code also raises SystemExit, which would stop the worker
        message, retry = _describe(error), True
    log.warning("document %s: %s", claim.document_id, message)
    try:
        steps.run(lambda store: store.fail(claim, message, retry))
    except (LostLease, psycopg.Error):  # without the database, the lease ends by itself
        return "lost"
    return "retry" if retry else "failed"


def _checkpoint(claim: Claim, settings: Settings, models: Models, steps: Steps) -> None:
    doc = _read(claim)
    start = time.perf_counter()
    cleaned, summary = steps.run(lambda _: _clean(doc, models, settings, pdf_of(claim)))
    log.info("document %s: clean %.1f s", claim.document_id, time.perf_counter() - start)
    if counts := ", ".join(f"{name} {summary[name]}" for name in COUNTS if name in summary):
        log.info("document %s: %s", claim.document_id, counts)
    if "pdf_captions" in summary:
        log.info("document %s: %s captions from the PDF", claim.document_id, len(summary["pdf_captions"]))
    steps.run(lambda store: store.save_cleaned(claim, cleaned, summary))


def _read(claim: Claim) -> dict:
    """The document of the file that was enqueued. BadInput if the file is another one now, or no DoclingDocument."""
    data = Path(claim.path).read_bytes()
    if hashlib.sha256(data).hexdigest() != claim.sha256:
        raise BadInput("the file has changed since it was enqueued")
    try:
        doc = json.loads(data)
    except (ValueError, RecursionError):  # ValueError: also bytes that are no text
        raise BadInput("the file is not JSON") from None
    if not isinstance(doc, dict) or doc.get("schema_name") != "DoclingDocument":
        raise BadInput("the file is not a DoclingDocument")
    return doc


def pdf_of(claim: Claim) -> Path | None:
    """The PDF next to the JSON, with the same name. A document without one is cleaned from its JSON alone."""
    pdf = Path(claim.path).with_suffix(".pdf")
    return pdf if pdf.is_file() else None


def _clean(doc: dict, models: Models, settings: Settings, pdf: Path | None = None) -> tuple[dict, dict]:
    """With the cascade if one of its models is switched on. Its answers are saved one by one, so a crash asks nothing twice."""
    if not (settings.vlm_enabled or settings.frontier_enabled):
        return clean(doc, models, None, pdf)
    with PostgresAnswers(settings.need("database_url")) as answers:
        return clean(doc, models, Cascade.from_settings(settings, answers), pdf)


def _save_items(store: Store, claim: Claim, settings: Settings) -> None:
    """If the connection breaks right after the commit, the next try finds the document done, and save_items calls that a lost
    lease. renew() knows the difference: it only accepts a finished document if this claim finished it."""
    try:
        store.save_items(claim)
    except LostLease:
        store.renew(claim, settings.lease_s)


def _describe(error: BaseException) -> str:
    """Class and place of an exception, never its text."""
    frame = traceback.extract_tb(error.__traceback__)[-1]
    return f"{type(error).__name__} at {Path(frame.filename).name}:{frame.lineno}"


# ---------- tasks ----------


@app.task(bind=True, name="src.workers.ingest_document")
def ingest_document(self, document_id: int) -> str:
    """While the database can't be reached, the message waits and no attempt is used up. If that takes too long, the document
    stays queued for recover()."""
    try:
        result, attempt = _ingest(document_id, settings(), f"{self.request.hostname}:{os.getpid()}")
    except psycopg.OperationalError as error:
        raise self.retry(exc=error, countdown=backoff(self.request.retries), max_retries=MAX_RETRIES)
    if result == "retry":  # a new message, because this one's retries are for the database
        self.apply_async((document_id,), countdown=backoff(attempt))
    return result


@app.task(name="src.workers.recover_documents")
def recover_documents() -> int:
    """recover() every minute. Only if the queue is empty: then whatever waits in the database has lost its message. Else it would
    send a whole backlog again every minute."""
    return 0 if queue_length() else len(recover(settings()))


# ---------- sending ----------


def send(ids: list[int]) -> None:
    """A message per document, over one connection."""
    with app.producer_or_acquire() as producer:
        for document_id in ids:
            ingest_document.apply_async((document_id,), producer=producer)


def document_files(target: Path) -> list[Path]:
    """The file, or the JSON files directly in the folder. The messages don't repeat the path: it may name a company."""
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise SystemExit("no such file or folder")
    files = sorted(f for f in target.glob("*.json") if f.is_file())
    if not files:
        raise SystemExit("no .json files in this folder")
    return files


def enqueue(target: Path, settings: Settings) -> tuple[int, int]:
    """Adds the documents to the database and sends the new ones. Returns how many were new and how many already known.

    All are read before the first is added, and added before the first is sent. What is added but not sent is found by recover()."""
    files = document_files(target)
    hashes = [_sha256(f, i, len(files)) for i, f in enumerate(files, 1)]
    with Store(settings.need("database_url")) as store:
        added = [store.add_document(str(f.resolve()), sha256) for f, sha256 in zip(files, hashes)]
    new = [document_id for document_id, is_new in added if is_new]
    send(new)
    return len(new), len(added) - len(new)


def _sha256(path: Path, number: int, total: int) -> str:
    try:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError as error:
        kind = type(error).__name__
    raise SystemExit(f"file {number} of {total} can't be read ({kind}); nothing was sent")


def recover(settings: Settings) -> list[int]:
    """Sends every document again that waits in the database: queued, or given up by a worker that died. Returns their ids. One
    that also still has a message is worked on once: the second message finds it claimed or done."""
    with Store(settings.need("database_url")) as store:
        ids = store.waiting(settings.max_attempts)
    send(ids)
    return ids


def retry_failed(document_id: int, settings: Settings) -> bool:
    """A failed document again, with all its attempts, from its checkpoint if it has one. False if it hasn't failed."""
    with Store(settings.need("database_url")) as store:
        if not store.reset(document_id):
            return False
    send([document_id])
    return True
