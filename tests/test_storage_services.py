"""The throwaway servers themselves: private, empty for every test, and gone afterwards whatever happens."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import psycopg
import pytest
import redis

pytest_plugins = "tests.services"

REPO = Path(__file__).resolve().parents[1]
left_open = []  # connections that a test forgot to close


def query(url: str, sql: str) -> list[tuple]:
    with psycopg.connect(url) as conn:
        cursor = conn.execute(sql)
        return cursor.fetchall() if cursor.description else []


# ---------- one test after the other ----------


@pytest.mark.parametrize("run", [1, 2])
def test_every_test_gets_an_empty_database(postgres, database_url, run):
    databases = query(postgres.url, "SELECT datname FROM pg_database WHERE datname LIKE 'test_%'")
    assert databases == [(database_url.rpartition("/")[2],)]  # the one of run 1 is gone, although a connection was open
    conn = psycopg.connect(database_url)
    left_open.append(conn)
    conn.execute("CREATE TABLE things (name text)")  # fails if it's there already
    conn.execute("INSERT INTO things VALUES ('Größe')")
    conn.commit()
    assert query(database_url, "SELECT name FROM things") == [("Größe",)]


@pytest.mark.parametrize("run", [1, 2])
def test_every_test_gets_an_empty_redis(redis_url, run):
    with redis.Redis.from_url(redis_url) as client, redis.Redis.from_url(redis_url, db=1) as other:
        assert (client.dbsize(), other.dbsize()) == (0, 0)
        assert client.set("a", "1") and other.set("b", "2") and client.get("a") == b"1"


# ---------- passwords ----------


def test_postgres_refuses_a_wrong_or_missing_password(postgres, monkeypatch, tmp_path):
    monkeypatch.delenv("PGPASSWORD", raising=False)
    monkeypatch.setenv("PGPASSFILE", str(tmp_path / "none"))
    with pytest.raises(psycopg.OperationalError, match="password authentication failed"):
        psycopg.connect(postgres.url.replace(postgres.password, "wrong"))
    with pytest.raises(psycopg.OperationalError, match="no password supplied"):
        psycopg.connect(postgres.url.replace(f":{postgres.password}", ""))


def test_redis_refuses_a_wrong_or_missing_password(redis_server):
    for url in (redis_server.url.replace(redis_server.password, "wrong"), redis_server.url.replace(f":{redis_server.password}@", "")):
        with redis.Redis.from_url(url) as client, pytest.raises(redis.AuthenticationError):
            client.ping()


def test_the_password_file_of_initdb_is_gone(postgres):
    assert not (postgres.log.parent / "password").exists()


def test_the_password_is_not_in_the_process_list_or_the_log(postgres, redis_server):
    everything = processes("")
    for server in (postgres, redis_server):
        assert processes(str(server.log.parent))  # it's in the list
        assert server.log.stat().st_size and server.password not in everything + server.log.read_text()


# ---------- stop and start ----------


def test_postgres_keeps_its_data_when_it_is_stopped_and_started(postgres, database_url):
    before = (postgres.url, postgres.password)
    query(database_url, "CREATE TABLE things AS SELECT 7 AS n")
    postgres.stop()
    postgres.stop()  # no harm
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(database_url)
    postgres.start()
    postgres.start()
    assert (postgres.url, postgres.password) == before
    assert query(database_url, "SELECT n FROM things") == [(7,)]


def test_redis_comes_back_empty_at_the_same_address(redis_server, redis_url):
    with redis.Redis.from_url(redis_url) as client:
        client.set("a", "1")
        redis_server.stop()
        with pytest.raises(redis.ConnectionError):
            client.ping()
        redis_server.start()
        assert redis_server.url == redis_url and client.dbsize() == 0


def test_a_test_may_leave_the_servers_stopped(postgres, redis_server):
    postgres.stop()
    redis_server.stop()


def test_the_next_test_gets_them_running(database_url, redis_url):
    assert query(database_url, "SELECT 1") == [(1,)]
    with redis.Redis.from_url(redis_url) as client:
        assert client.ping()


# ---------- when starting goes wrong (the plugin is imported inside the tests, so that pytest loads it first) ----------


@pytest.mark.parametrize("name", ["start_postgres", "start_redis"])
def test_a_port_that_is_taken_is_not_used(name, tmp_path, monkeypatch):
    from tests import services

    good = services.free_port()
    with socket.create_server(("127.0.0.1", 0)) as taken:
        busy = taken.getsockname()[1]
        ports = [busy, busy, good]
        monkeypatch.setattr(services, "free_port", lambda: ports.pop(0))
        server = getattr(services, name)(tmp_path)
        server.stop()
        assert f":{good}/" in server.url and not ports
        ports = [busy] * 3
        (tmp_path / "again").mkdir()
        with pytest.raises(RuntimeError, match="(?s)in use 3 times.*in use"):
            getattr(services, name)(tmp_path / "again")
    assert wait_until_gone(tmp_path) == ""


def test_a_server_that_does_not_start_is_an_error_with_its_log(tmp_path, monkeypatch):
    from tests import services

    monkeypatch.setattr(services, "START_TIMEOUT_S", 1)
    command = ["/bin/sh", "-c", "echo no such setting; exit 1"]
    server = services.Server(tmp_path, command, "TERM", "redis://:x@127.0.0.1:{port}/0", "x", services.login_redis)
    with pytest.raises(RuntimeError, match="(?s)isn't ready after 1 s.*no such setting"):
        server.start()


def test_missing_programs_skip_the_test(tmp_path, monkeypatch):
    from tests import services

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(services, "HOMEBREW", str(tmp_path))
    for start in (services.start_postgres, services.start_redis):
        with pytest.raises(pytest.skip.Exception, match="isn't installed"):
            start(tmp_path)


# ---------- a whole test run ----------

INNER = """
import os, signal
from pathlib import Path
from urllib.parse import urlsplit

import psycopg, redis

pytest_plugins = "tests.services"

def test_servers(postgres, database_url, redis_server, redis_url):
    conn, client = psycopg.connect(database_url), redis.Redis.from_url(redis_url)
    assert conn.execute("SELECT 1").fetchone() == (1,) and client.ping()
    with Path({ports!r}).open("a") as f:
        f.write(f"{{urlsplit(postgres.url).port}} {{urlsplit(redis_server.url).port}}\\n")
    {end}
"""
ENDS = {"pass": ("pass", 0), "fail": ("assert False", 1), "killed": ("os.kill(os.getpid(), signal.SIGKILL)", -signal.SIGKILL)}


@pytest.mark.parametrize("end", ENDS)
def test_one_server_for_all_modules_and_none_afterwards(tmp_path, end):
    code, returncode = ENDS[end]
    ports = tmp_path / "ports"
    for name, last in (("test_inner_1.py", "pass"), ("test_inner_2.py", code)):
        (tmp_path / name).write_text(INNER.format(ports=str(ports), end=last))
    base = tmp_path / "base"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={base}", str(tmp_path)]
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    res = subprocess.run(command, check=False, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == returncode, res.stdout + res.stderr
    first, second = ports.read_text().splitlines()
    assert first == second
    assert wait_until_gone(base) == ""
    for port in first.split():
        with socket.socket() as s:
            assert s.connect_ex(("127.0.0.1", int(port))) != 0


def processes(text: str) -> str:
    """The command lines that contain the text."""
    ps = subprocess.run(["ps", "-axww", "-o", "command="], check=False, capture_output=True, text=True, errors="replace")
    lines = ps.stdout.splitlines()
    return "\n".join(line for line in lines if text in line)


def wait_until_gone(folder: Path) -> str:
    """What still runs in the folder after 10 s at most."""
    deadline = time.monotonic() + 10
    while (found := processes(str(folder))) and time.monotonic() < deadline:
        time.sleep(0.1)
    return found
