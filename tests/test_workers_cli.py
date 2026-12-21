"""python -m src.workers on a throwaway PostgreSQL and Redis: every command in this process, and a worker in one of its own.

Everything that a command prints or logs goes through run(), which checks that it holds no password, URL or path.
"""

import logging
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from src.config import Settings
from src.storage.store import Store
from src.workers import __main__ as cli
from src.workers import app as app_module
from src.workers.app import app, queue_length
from tests.test_storage import expire, row
from tests.test_workers import FOLDER, REPO, add, wait_for

pytest_plugins = "tests.services"

# Runs the real command, but .env is never read.
COMMAND = (
    "import functools, runpy; from src.config import Settings; "
    "Settings.load = functools.partial(Settings.load.__func__, Settings, env_file=None); "
    "runpy.run_module('src.workers', run_name='__main__', alter_sys=True)"
)


# ---------- helpers ----------


@pytest.fixture
def use(monkeypatch):
    """use(settings): what the CLI finds instead of the environment and .env."""
    monkeypatch.setattr(app_module, "_settings", None)

    def use(settings: Settings) -> Settings:
        monkeypatch.setattr(app_module, "load_settings", lambda: settings)
        return settings

    return use


@pytest.fixture
def ready(database_url, redis_url, use) -> Settings:
    with Store(database_url) as store:
        store.init()
    return use(Settings(database_url=database_url, redis_url=redis_url, vlm_enabled=False))


@pytest.fixture
def folder(tmp_path) -> Path:
    path = tmp_path / FOLDER
    path.mkdir()
    return path


@pytest.fixture
def run(capsys, caplog, request):
    """run(*argv): the exit code, and what is printed. The message of a SystemExit is what Python prints to stderr."""
    caplog.set_level(logging.INFO)

    def run(*argv) -> tuple[int, str]:
        code, message = 0, ""
        try:
            cli.main([str(a) for a in argv])
        except SystemExit as e:
            assert e.__context__ is None and e.__cause__ is None  # nothing of the original error
            code, message = (1, e.code) if isinstance(e.code, str) else (e.code, "")
        out, err = capsys.readouterr()
        assert_quiet(out + err + message + caplog.text, request)
        assert err == "" and not (out and message)
        return code, out + message

    return run


def assert_quiet(text: str, request) -> None:
    secrets = [FOLDER, "postgresql://", "redis://:p@", "127.0.0.1", "Traceback"]
    for name in ("postgres", "redis_server"):
        if name in request.fixturenames:
            server = request.getfixturevalue(name)
            secrets += [server.password, str(urlsplit(server.url).port)]
    assert not [s for s in secrets if s in text]


def fail(ready: Settings, folder: Path, n: int) -> int:
    """Adds document n and marks it failed."""
    document_id = add(ready, folder, b"%d" % n, f"{n}.json")
    with Store(ready.database_url) as store:
        store.fail(store.claim(document_id, "w", 60, 3), "broken", retry=False)
    return document_id


# ---------- commands ----------


def test_enqueue(ready, folder, run):
    for i in range(3):
        (folder / f"{i}.json").write_text(str(i))
    assert run("enqueue", folder / "0.json") == (0, "1 new document sent, 0 already known\n")
    assert run("enqueue", folder) == (0, "2 new documents sent, 1 already known\n")
    assert run("enqueue", folder) == (0, "0 new documents sent, 3 already known\n")
    assert queue_length() == 3


def test_enqueue_bad_input(ready, folder, run):
    assert run("enqueue", folder) == (1, "no .json files in this folder")
    assert run("enqueue", folder / "missing") == (1, "no such file or folder")
    assert run("enqueue", folder / ("x" * 300)) == (1, "the file or folder can't be read (OSError)")
    assert queue_length() == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_enqueue_without_permission(ready, folder, run):
    (folder / "a.json").write_text("{}")
    folder.chmod(0)
    try:
        assert run("enqueue", folder / "a.json") == (1, "the file or folder can't be read (PermissionError)")
    finally:
        folder.chmod(0o700)
    (folder / "a.json").chmod(0)
    code, message = run("enqueue", folder)
    assert code == 1 and message.startswith("file 1 of 1 can't be read")


def test_recover(ready, folder, run):
    assert run("recover") == (0, "0 documents sent again\n")
    for i in range(3):
        add(ready, folder, b"%d" % i, f"{i}.json")
    with Store(ready.database_url) as store:
        store.claim(1, "w", 60, 3)
        store.claim(2, "crashed", 60, 3)
    expire(ready.database_url, 2)
    assert run("recover") == (0, "2 documents sent again\n") and queue_length() == 2


def test_retry(ready, folder, run):
    queued, failed = add(ready, folder, b"[]"), fail(ready, folder, 1)
    for document_id in (queued, 999, 10**30):
        assert run("retry", document_id) == (1, f"document {document_id} has not failed")
    assert queue_length() == 0
    assert run("retry", failed) == (0, f"document {failed} queued again\n")
    assert queue_length() == 1 and row(ready.database_url, failed)[:2] == ("queued", 0)


def test_status(ready, folder, run):
    assert run("status") == (0, "queued  0\nrunning 0\ndone    0\nfailed  0\n")
    add(ready, folder, b"[]")
    ids = [str(fail(ready, folder, n)) for n in range(20)]
    counts = "queued  1\nrunning 0\ndone    0\nfailed  {}\n"
    assert run("status") == (0, counts.format(20) + f"failed documents: {', '.join(ids)}\n")
    fail(ready, folder, 20)
    assert run("status") == (0, counts.format(21) + f"first 20 failed documents: {', '.join(ids)}\n")


def test_start(ready, run, monkeypatch):
    started = []
    monkeypatch.setattr(app, "worker_main", started.append)
    assert run("start") == run("start", "--concurrency", 3) == run("start", "--concurrency", 2, "--beat") == (0, "")
    assert started[0] == ["worker", "--loglevel", "INFO"]
    assert started[1] == [*started[0], "--concurrency", "3"]
    assert started[2][:-1] == [*started[0], "--concurrency", "2", "--beat", "--schedule"]
    assert app.conf.broker_url == ready.redis_url


@pytest.mark.parametrize("argv", [[], ["stop"], ["enqueue"], ["retry"], ["retry", "x"], ["start", "--concurrency", "0"]])
def test_wrong_arguments(argv, monkeypatch, capsys):
    monkeypatch.setattr(app_module, "load_settings", lambda: pytest.fail("settings were read"))
    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2 and "usage: python -m src.workers" in capsys.readouterr().err


# ---------- errors ----------


@pytest.mark.parametrize("name", ["database_url", "redis_url"])
def test_missing_url(name, use, run):
    given = Settings(database_url="postgresql://u:pass-d@127.0.0.1:1/x", redis_url="redis://:pass-r@127.0.0.1:1/0")
    use(replace(given, **{name: None}))
    code, message = run("status")
    assert code == 1 and message.startswith(f"{name.upper()} is not set") and "pass-" not in message


@pytest.mark.parametrize("url", [
    "redis://:left/right@127.0.0.1:6379/0", "redis://:left#right@127.0.0.1:6379/0", "redis://:left@[::1/0",
    "http://:left@127.0.0.1:6379/0", "127.0.0.1:6379", "redis://:left@127.0.0.1:6379/right",
])  # fmt: skip
def test_malformed_redis_url(url, use, run):
    use(Settings(database_url="postgresql://127.0.0.1:1/x", redis_url=url))
    code, message = run("recover")
    assert code == 1 and message.startswith("REDIS_URL is not valid") and "left" not in message and "right" not in message


def test_missing_tables(database_url, redis_url, use, run):
    use(Settings(database_url=database_url, redis_url=redis_url))
    assert run("status") == (1, 'database error: relation "documents" does not exist')


def test_error_of_the_status_query(ready, run, monkeypatch):
    """The query of this module hides what psycopg would show, like those of the Store."""
    monkeypatch.setattr(Store, "counts", lambda self: self.conn.execute("ALTER TABLE documents DROP COLUMN status") and {})
    code, message = run("status")
    assert code == 1 and message == 'database error: column "status" does not exist'


def test_stopped_postgres(ready, folder, postgres, run):
    (folder / "a.json").write_text("{}")
    postgres.stop()
    for argv in (["enqueue", folder], ["recover"], ["retry", 1], ["status"]):
        code, message = run(*argv)
        assert code == 1 and message.startswith("database error: could not connect") and "\n" not in message
    assert queue_length() == 0


def test_stopped_redis(ready, folder, redis_server, run):
    (folder / "a.json").write_text("{}")
    failed = fail(ready, folder, 1)
    redis_server.stop()
    start = time.monotonic()
    for argv in (["enqueue", folder / "a.json"], ["recover"], ["retry", failed]):
        code, message = run(*argv)
        assert code == 1 and message.startswith("Redis error (") and "\n" not in message
    assert time.monotonic() - start < 30
    assert run("status")[0] == 0  # needs no Redis
    redis_server.start()
    assert run("recover") == (0, "2 documents sent again\n")  # nothing was lost


# ---------- the real command ----------


def environment(settings: Settings) -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "DATABASE_URL": settings.database_url, "REDIS_URL": settings.redis_url, "VLM_ENABLED": "false"}


@pytest.mark.parametrize("problem", ["stopped", "wrong password"])
def test_redis_error_of_the_real_command_is_one_line(ready, folder, redis_server, request, problem):
    """The wrong password needs a new process: Celery keeps its open connections, also if the URL changes."""
    add(ready, folder, b"{}")
    if problem == "stopped":
        redis_server.stop()
    else:
        ready = replace(ready, redis_url=ready.redis_url.replace("redis://:", "redis://:wrong"))
    done = subprocess.run([sys.executable, "-c", COMMAND, "recover"], check=False, cwd=REPO, env=environment(ready),
                          capture_output=True, text=True, timeout=60)  # fmt: skip
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.startswith("Redis error (") and done.stderr.count("\n") == 1
    assert_quiet(done.stderr, request)
    assert "wrong" not in done.stderr


def test_start_works_on_a_document(ready, folder, run, tmp_path):
    """The child of the worker gets its settings also if this module is the main program."""
    document_id = add(ready, folder)
    assert run("recover") == (0, "1 document sent again\n")
    log = tmp_path / "worker.log"
    command = [sys.executable, "-c", COMMAND, "start", "--concurrency", "1"]
    with log.open("wb") as out:
        process = subprocess.Popen(command, cwd=REPO, env=environment(ready), stdout=out, stderr=out, start_new_session=True)
    try:
        wait_for(lambda: row(ready.database_url, document_id)[0] not in ("queued", "running"), 60)
        process.terminate()
        assert process.wait(30) == 0
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    text = log.read_text()
    assert row(ready.database_url, document_id) == ("done", 1, 1, None), text
    assert re.search(rf"document {document_id}: done \d+\.\d s", text)
    for secret in (FOLDER, urlsplit(ready.database_url).password, urlsplit(ready.redis_url).password):
        assert secret not in text
    assert run("status") == (0, "queued  0\nrunning 0\ndone    1\nfailed  0\n")
