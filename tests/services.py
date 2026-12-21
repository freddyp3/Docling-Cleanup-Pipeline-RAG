"""Throwaway PostgreSQL and Redis servers for the tests, as a pytest plugin.

A test module that needs them names this file as a plugin and asks for the fixtures:

    import psycopg

    pytest_plugins = "tests.services"

    def test_something(database_url, redis_url):
        with psycopg.connect(database_url) as conn:
            ...

Don't import the fixtures: an imported session fixture starts a server per module instead of one per test run.

    database_url   test      URL of a new, empty database. It's dropped after the test, also if connections are still open.
    redis_url      test      URL of the Redis server, emptied before the test.
    postgres       session   the server itself, for tests that stop it: url, password, log, stop(), start()
    redis_server   session   the same for Redis. It keeps nothing on disk, so it's empty after stop() and start().

After stop(), start() brings the server back with the same port and password, and PostgreSQL with the same data. A test that
leaves a server stopped does no harm: the next database_url or redis_url starts it again.

The servers listen on 127.0.0.1 only, on free ports, with a generated password, and keep everything in pytest's temp folder.
They stop with the test run, also if it fails or is killed with -9. Without the programs, the tests are skipped.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

HOMEBREW = "/opt/homebrew/bin"  # not always in PATH, e.g. in an IDE
START_TIMEOUT_S = 20
STOP_TIMEOUT_S = 10
# The shell waits for a line or the end of its input, which comes by itself when pytest dies. Then it stops the server.
RUN = '"$@" & pid=$!; read _; kill -$SIG $pid; wait $pid'


class Server:
    """One server program. It's ready when a login with the generated password works, so another server is never taken for it."""

    def __init__(self, folder: Path, command: list[str], stop_signal: str, url: str, password: str, login: Callable[[str], None]):
        """command: without the port, which is added at the end. url: with {port}. login: raises as long as the server isn't ready."""
        self.password = password
        self.log = folder / "server.log"
        self.url = ""
        self._folder, self._command, self._signal, self._url, self._login = folder, command, stop_signal, url, login
        self._port: int | None = None
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        """Does nothing if it's running. Between finding a free port and using it, someone else may take it: then try another."""
        if self._process:
            return
        for _ in range(3):
            if self._start_on(self._port or free_port()):
                return
        raise RuntimeError(f"{self._command[0]}: the port was in use 3 times\n{self._end_of_log()}")

    def stop(self) -> None:
        """Does nothing if it's stopped."""
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.communicate(b"\n", timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    def _start_on(self, port: int) -> bool:
        """False if the port is in use."""
        url = self._url.format(port=port)
        with self.log.open("ab") as log:
            before = log.tell()
            self._process = subprocess.Popen(
                ["/bin/sh", "-c", RUN, "sh", *self._command, str(port)],
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, cwd=self._folder,
                env=environment(SIG=self._signal), start_new_session=True,  # Ctrl-C is for pytest, which then stops the server
            )  # fmt: skip
        try:
            deadline = time.monotonic() + START_TIMEOUT_S
            while time.monotonic() < deadline:
                try:
                    self._login(url)
                except (psycopg.OperationalError, redis.RedisError):
                    # The shell lives on if the server has died, so only the log tells.
                    if b"in use" in self.log.read_bytes()[before:]:
                        self.stop()
                        return False
                    time.sleep(0.05)
                else:
                    self.url, self._port = url, port
                    return True
        except BaseException:
            self.stop()
            raise
        self.stop()
        raise RuntimeError(f"{self._command[0]} isn't ready after {START_TIMEOUT_S} s\n{self._end_of_log()}")

    def _end_of_log(self) -> str:
        return self.log.read_text(errors="replace")[-2000:]


def start_postgres(folder: Path) -> Server:
    initdb, program = find("initdb"), find("postgres")
    password, password_file, data = secrets.token_hex(16), folder / "password", folder / "data"
    password_file.write_text(password)
    made = subprocess.run(
        [initdb, "-D", data, "-U", "tester", "--pwfile", password_file, "--auth=scram-sha-256", "-E", "UTF8", "--locale=C", "-N"],
        check=False, env=environment(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace",
    )  # fmt: skip
    password_file.unlink()
    if made.returncode:
        raise RuntimeError(f"initdb failed\n{made.stdout[-2000:]}")
    # No unix socket: its path would be too long in a temp folder. INT: stop now, don't wait for open connections.
    options = ["-c", "listen_addresses=127.0.0.1", "-c", "unix_socket_directories=", "-c", "fsync=off"]
    url = f"postgresql://tester:{password}@127.0.0.1:{{port}}/postgres"
    server = Server(folder, [program, "-D", str(data), *options, "-p"], "INT", url, password, login_postgres)
    server.start()
    return server


def start_redis(folder: Path) -> Server:
    program = find("redis-server")
    password, config = secrets.token_hex(16), folder / "redis.conf"
    # In a file, so that ps doesn't show the password. The title stays the command line, so that ps shows the folder.
    config.write_text(f'bind 127.0.0.1\nrequirepass {password}\nsave ""\nappendonly no\ndir ./\nset-proc-title no\n')
    url = f"redis://:{password}@127.0.0.1:{{port}}/0"
    server = Server(folder, [program, str(config), "--port"], "TERM", url, password, login_redis)
    server.start()
    return server


def find(program: str) -> str:
    path = shutil.which(program, path=os.pathsep.join([os.environ.get("PATH", ""), HOMEBREW]))
    if path is None:
        pytest.skip(f"{program} isn't installed")
    return path


def environment(**more: str) -> dict[str, str]:
    """Nothing else from the developer's environment: it may hold PG* variables, and keys that are none of a server's business."""
    return {"PATH": os.environ.get("PATH", os.defpath), "LC_ALL": "C", **more}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def login_postgres(url: str) -> None:
    psycopg.connect(url, connect_timeout=2).close()


def login_redis(url: str) -> None:
    with redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2, retry=Retry(NoBackoff(), 0)) as client:
        client.ping()


# ---------- fixtures ----------


@pytest.fixture(scope="session")
def postgres(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    folder = tmp_path_factory.mktemp("postgres")
    server = start_postgres(folder)
    yield server
    server.stop()
    shutil.rmtree(folder / "data")  # 40 MB, and pytest keeps the folders of the last 3 runs


@pytest.fixture
def database_url(postgres: Server) -> Iterator[str]:
    name = f"test_{secrets.token_hex(8)}"
    postgres.start()
    with psycopg.connect(postgres.url, autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name}")
    yield postgres.url.removesuffix("postgres") + name
    postgres.start()
    with psycopg.connect(postgres.url, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture(scope="session")
def redis_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    server = start_redis(tmp_path_factory.mktemp("redis"))
    yield server
    server.stop()


@pytest.fixture
def redis_url(redis_server: Server) -> str:
    redis_server.start()
    with redis.Redis.from_url(redis_server.url) as client:
        client.flushall()
    return redis_server.url
