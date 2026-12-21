"""A Celery worker for test_workers_processes.py: the real one, plus places where a test can stop it or let it crash.

    python -m tests.workers_testapp CONCURRENCY [more options of `celery worker`]

Settings come from the environment, never from .env. The variable WORKERS_TEST_PLAN holds JSON:

    marker_dir   a folder. Every step appends "pid document_id" to the file with its name, so the test can count and wait.
    die          {step: [document ids]}: kill -9 of this process when it reaches the step, every time
    hold         {step: [document ids]}: wait at the step until the test creates the file release-<step> in marker_dir

The steps: models (loading them, no document), clean (its start), after_checkpoint (before save_items), in_store (in the
transaction of save_items: the texts are written, and one picture). The figure model is made unsure about every picture, so that
the cascade has something to ask.

On macOS a pool child is a new Python that imports this file again, as __mp_main__. So everything is at module level, and only the
start of the worker is under __name__ == "__main__".
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

from src.config import Settings
from src.pipeline.steps import Models
from src.storage import rows
from src.storage.store import Claim, Store
from src.workers import tasks
from src.workers.app import app, configure, worker_argv
from tests.test_cascade import all_unsure

HOLD_S = 120  # a test that has gone away doesn't leave a process waiting for ever
PLAN = json.loads(os.environ["WORKERS_TEST_PLAN"])
MARKERS = Path(PLAN["marker_dir"])
_document: int | None = None  # the one that this process has claimed

real_clean, real_load, real_picture_rows = tasks.clean, Models.load, rows.picture_rows


def step(name: str) -> None:
    with (MARKERS / name).open("a") as f:
        f.write(f"{os.getpid()} {_document}\n")
    if _document in PLAN.get("die", {}).get(name, []):
        os.kill(os.getpid(), signal.SIGKILL)
    if _document in PLAN.get("hold", {}).get(name, []):
        deadline = time.monotonic() + HOLD_S
        while not (MARKERS / f"release-{name}").exists():
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(0.02)


def load() -> Models:
    step("models")
    models = real_load()
    return replace(models, figures=all_unsure(models).figures)


def clean(*args):
    step("clean")
    return real_clean(*args)


class TestStore(Store):
    def claim(self, *args) -> Claim | None:
        global _document
        claim = super().claim(*args)
        _document = claim and claim.document_id
        return claim

    def save_items(self, claim: Claim) -> None:
        step("after_checkpoint")
        super().save_items(claim)


def picture_rows(*args):
    """A generator: save_items asks for the rows while it writes them, so the step is in the middle of the writing."""
    first, *others = real_picture_rows(*args)
    yield first
    step("in_store")
    yield from others


configure(Settings.load(env=os.environ, env_file=None))
tasks.BASE_S, tasks.CAP_S = 0.2, 2
tasks.clean, tasks.Store, Models.load, rows.picture_rows = clean, TestStore, load, picture_rows

if __name__ == "__main__":
    app.worker_main([*worker_argv(int(sys.argv[1])), *sys.argv[2:]])
