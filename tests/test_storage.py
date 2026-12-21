"""The Store and PostgresAnswers on a real, throwaway PostgreSQL: claims, fencing, checkpoint, rows, errors.

Threads have a Store each and are started together by a barrier. A lease is made to expire by moving lease_until in SQL, never
by sleeping. Names: thread tests contain "concurrent", lease tests "lease", the big document "large".
"""

import base64
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import psycopg
import pytest

from src.cascade.types import Answer
from src.config import Settings
from src.storage import __main__ as cli
from src.storage import store as store_module
from src.storage.store import Claim, LostLease, PostgresAnswers, Store
from tests.test_captioning import H, W, make_doc
from tests.test_merging import data as table_data

pytest_plugins = "tests.services"

REPO = Path(__file__).resolve().parents[1]
BOX = (100, 700, 300, 500)
LEASE = 60.0
SECRET = "Report text that must stay in the database"


# ---------- helpers ----------


@pytest.fixture
def store(database_url):
    with Store(database_url) as s:
        s.init()
        yield s


def sql(url: str, query: str, params: tuple = ()) -> list[tuple]:
    """On a connection of its own, committed at once."""
    with psycopg.connect(url, autocommit=True) as conn:
        cursor = conn.execute(query, params)
        return cursor.fetchall() if cursor.description else []


def expire(url: str, document_id: int) -> None:
    sql(url, "UPDATE documents SET lease_until = clock_timestamp() - interval '1 second' WHERE id = %s", (document_id,))


def row(url: str, document_id: int) -> tuple:
    """status, attempts, claims, error"""
    return sql(url, "SELECT status, attempts, claims, error FROM documents WHERE id = %s", (document_id,))[0]


def snapshot(url: str, document_id: int) -> dict:
    """Everything the database holds about a document."""
    return {
        table: sql(url, f"SELECT * FROM {table} WHERE {column} = %s ORDER BY 2", (document_id,))
        for table, column in [("documents", "id"), ("cleaned_documents", "document_id"), ("texts", "document_id"),
                              ("pictures", "document_id"), ("tables", "document_id")]
    }  # fmt: skip


def items(url: str, document_id: int) -> dict[str, list[tuple]]:
    """The rows of the three item tables, without the document id."""
    return {table: sql(url, f"SELECT * FROM {table} WHERE document_id = %s ORDER BY ref", (document_id,)) for table in
            ("texts", "pictures", "tables")}  # fmt: skip


def free_port() -> int:
    """A port where nothing listens (tests.services is a plugin: importing it would keep pytest from rewriting its asserts)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def png(size: int = 2000, seed: int = 0) -> str:
    return "data:image/png;base64," + base64.b64encode(random.Random(seed).randbytes(size)).decode()


def document(words: str = "Words on page one") -> dict:
    """A picture with its caption, a text, and a table with its caption."""
    texts = [(1, BOX, "caption", "Figure 1: Map"), (1, BOX, "text", words), (1, BOX, "caption", "Table 1: Holes")]
    doc = make_doc([(1, BOX, [0])], texts, [(1, BOX, [2])])
    doc["pictures"][0]["image"] = {"uri": png()}
    doc["tables"][0]["data"] = table_data([["Hole", "Au"], ["DH-1", "3"]])
    doc["body"]["children"] = [{"$ref": ref} for ref in ("#/texts/1", "#/pictures/0", "#/tables/0")]  # captions inside
    return doc


def claimed(store: Store, sha: str = "a" * 64, path: str = "in/report.json") -> Claim:
    document_id, _ = store.add_document(path, sha)
    claim = store.claim(document_id, "worker-1", LEASE, 3)
    assert claim is not None
    return claim


def finished(store: Store, doc: dict | None = None, sha: str = "a" * 64) -> Claim:
    claim = claimed(store, sha)
    store.save_cleaned(claim, doc or document(), {"pages": 1})
    store.save_items(claim)
    return claim


def together(n: int, work) -> list:
    """work(i) in n threads at once (a barrier starts them). The results in order; the first exception is raised."""
    barrier, results, errors = threading.Barrier(n), [None] * n, []

    def run(i: int) -> None:
        try:
            barrier.wait(timeout=30)
            results[i] = work(i)
        except BaseException as e:  # noqa: BLE001 - raised in the main thread
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "a thread hangs"
    if errors:
        raise errors[0]
    return results


class Background:
    """A call in a thread: result() waits for it and returns its value or raises its exception."""

    def __init__(self, work):
        self.value, self.error = None, None
        self.thread = threading.Thread(target=self._run, args=(work,))
        self.thread.start()

    def _run(self, work) -> None:
        try:
            self.value = work()
        except BaseException as e:  # noqa: BLE001 - raised in result()
            self.error = e

    def result(self):
        self.thread.join(timeout=60)
        assert not self.thread.is_alive(), "the call hangs"
        if self.error:
            raise self.error
        return self.value


def wait_for_lock_waits(url: str, n: int) -> None:
    """Until n connections of this database wait for a lock."""
    deadline = time.monotonic() + 20
    query = "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"
    while sql(url, query)[0][0] < n:
        assert time.monotonic() < deadline, f"not {n} connections waiting for a lock"
        time.sleep(0.02)


def hold_texts_lock(url: str) -> psycopg.Connection:
    """A connection that locks the table texts until it's closed: save_items then waits at its DELETE, with the row lock held."""
    conn = psycopg.connect(url)
    conn.execute("LOCK TABLE texts IN ACCESS EXCLUSIVE MODE")
    return conn


# ---------- claims ----------


def test_concurrent_claims_one_winner(store, database_url):
    """20 threads, a connection each, claim the same document; 5 queued documents, and 5 running with an expired lease."""
    ids = [store.add_document(f"in/{i}.json", f"{i:064x}")[0] for i in range(10)]
    for document_id in ids[5:]:
        assert store.claim(document_id, "crashed", LEASE, 5)
        expire(database_url, document_id)
    stores = [Store(database_url) for _ in range(20)]
    try:
        for document_id in ids:
            before = row(database_url, document_id)
            claims = together(20, lambda i, d=document_id: stores[i].claim(d, f"worker-{i}", LEASE, 5))
            won = [c for c in claims if c is not None]
            assert len(won) == 1 and claims.count(None) == 19
            after = row(database_url, document_id)
            assert after[:3] == ("running", before[1] + 1, before[2] + 1)
            assert (won[0].attempt, won[0].token) == after[1:3]
            assert (won[0].path, won[0].sha256) == (f"in/{ids.index(document_id)}.json", f"{ids.index(document_id):064x}")
    finally:
        for s in stores:
            s.close()


def test_concurrent_add_document(store, database_url):
    stores = [Store(database_url) for _ in range(20)]
    try:
        added = together(20, lambda i: stores[i].add_document(f"in/copy-{i}.json", "b" * 64))
    finally:
        for s in stores:
            s.close()
    assert len({document_id for document_id, _ in added}) == 1
    assert [new for _, new in added].count(True) == 1
    assert sql(database_url, "SELECT count(*) FROM documents") == [(1,)]


def test_concurrent_init_on_an_empty_database(database_url):
    def init(i: int) -> None:
        with Store(database_url) as s:
            s.init()

    together(8, init)
    tables = sql(database_url, "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")
    assert [t for (t,) in tables] == ["cleaned_documents", "documents", "model_answers", "pictures", "tables", "texts"]


def test_claim_of_unknown_done_and_running_documents(store):
    assert store.claim(12345, "w", LEASE, 3) is None
    claim = finished(store)
    assert store.claim(claim.document_id, "w", LEASE, 3) is None  # done
    running = claimed(store, "c" * 64)
    assert store.claim(running.document_id, "w", LEASE, 3) is None  # lease not over


def test_add_document_new_path_only_while_queued_or_failed(store, database_url):
    assert store.add_document("old/a.json", "a" * 64) == (1, True)
    assert store.add_document("new/a.json", "a" * 64) == (1, False)

    def path() -> str:
        return sql(database_url, "SELECT path FROM documents WHERE id = 1")[0][0]

    assert path() == "new/a.json"  # queued
    claim = store.claim(1, "w", LEASE, 3)
    store.add_document("moved/a.json", "a" * 64)
    assert path() == "new/a.json" and claim.path == "new/a.json"  # running
    store.fail(claim, "broken", retry=False)
    store.add_document("moved/a.json", "a" * 64)
    assert path() == "moved/a.json"  # failed
    assert store.reset(1)
    claim = store.claim(1, "w", LEASE, 3)
    store.save_cleaned(claim, document(), {})
    store.save_items(claim)
    assert store.add_document("again/a.json", "a" * 64) == (1, False)
    assert path() == "moved/a.json"  # done


def test_counts_has_all_statuses(store):
    assert store.counts() == {"queued": 0, "running": 0, "done": 0, "failed": 0}
    finished(store)
    claimed(store, "b" * 64)
    store.fail(claimed(store, "c" * 64), "x", retry=False)
    store.add_document("d.json", "d" * 64)
    store.add_document("e.json", "e" * 64)
    assert store.counts() == {"queued": 2, "running": 1, "done": 1, "failed": 1}


# ---------- fencing: a stale claim can't write ----------


def stale_claim_cannot_write(store: Store, url: str, a: Claim, b_store: Store, b: Claim) -> None:
    """A's renew, save_cleaned, save_items and fail raise LostLease, before and after B's save_items; nothing of B changes."""
    b_store.save_cleaned(b, document("B's words"), {"by": "B"})
    for b_finished in (False, True):
        if b_finished:
            b_store.save_items(b)
        before = snapshot(url, b.document_id)
        for write in (lambda: store.renew(a, LEASE), lambda: store.save_cleaned(a, document("A's words"), {"by": "A"}),
                      lambda: store.save_items(a), lambda: store.fail(a, "A gives up", retry=False),
                      lambda: store.fail(a, "A retries", retry=True)):  # fmt: skip
            with pytest.raises(LostLease):
                write()
        assert snapshot(url, b.document_id) == before
    assert row(url, b.document_id)[0] == "done"
    assert store.load_cleaned(b.document_id) == (document("B's words"), {"by": "B"})
    assert "B's words" in {t[-1] for t in items(url, b.document_id)["texts"]}


def test_lease_stale_claim_cannot_write(store, database_url):
    a = claimed(store)
    store.save_cleaned(a, document("A's words"), {"by": "A"})
    expire(database_url, a.document_id)
    with Store(database_url) as other:
        b = other.claim(a.document_id, "worker-2", LEASE, 3)
        assert (b.attempt, b.token) == (2, 2)
        stale_claim_cannot_write(store, database_url, a, other, b)


def test_lease_stale_claim_cannot_write_after_a_reset(store, database_url):
    """reset sets attempts to 0, so A and B are both attempt 1: only the token tells them apart."""
    a = claimed(store)
    expire(database_url, a.document_id)
    assert store.waiting(max_attempts=1) == []  # A ran out of attempts: failed
    assert store.reset(a.document_id)
    with Store(database_url) as other:
        b = other.claim(a.document_id, "worker-2", LEASE, 3)
        assert (a.attempt, b.attempt) == (1, 1) and (a.token, b.token) == (1, 2)
        stale_claim_cannot_write(store, database_url, a, other, b)


@pytest.mark.parametrize("end", ["done", "retry", "failed"])
def test_lease_claim_that_ended_cannot_write(store, database_url, end):
    """Same token, but the document is no longer running: a stray write of the same worker changes nothing."""
    claim = claimed(store)
    store.save_cleaned(claim, document(), {"pages": 1})
    if end == "done":
        store.save_items(claim)
    else:
        store.fail(claim, "broken", retry=end == "retry")
    before = snapshot(database_url, claim.document_id)
    for write in (lambda: store.save_cleaned(claim, document("Later"), {}), lambda: store.save_items(claim),
                  lambda: store.fail(claim, "again", retry=True)):  # fmt: skip
        with pytest.raises(LostLease):
            write()
    if end != "done":
        with pytest.raises(LostLease):
            store.renew(claim, LEASE)
    assert snapshot(database_url, claim.document_id) == before


def test_lease_stale_claim_while_save_items_runs(store, database_url):
    """B is inside save_items, its row lock held, its lease already over. A wakes up: LostLease. A new claim gets None, because the
    locked row is skipped. B finishes."""
    a = claimed(store)
    expire(database_url, a.document_id)
    with Store(database_url) as b_store, Store(database_url) as c_store:
        b = b_store.claim(a.document_id, "worker-2", LEASE, 5)
        b_store.save_cleaned(b, document("B's words"), {})
        expire(database_url, b.document_id)  # still valid, nobody took it
        locker = hold_texts_lock(database_url)
        try:
            saving = Background(lambda: b_store.save_items(b))
            wait_for_lock_waits(database_url, 1)
            stale = Background(lambda: store.save_cleaned(a, document("A's words"), {}))
            assert c_store.claim(b.document_id, "worker-3", LEASE, 5) is None
        finally:
            locker.close()
        saving.result()
        with pytest.raises(LostLease):
            stale.result()
    assert row(database_url, b.document_id)[:3] == ("done", 2, 2)
    assert store.load_cleaned(b.document_id)[0] == document("B's words")


def test_lease_renew_while_save_items_of_the_same_claim_commits(store, database_url):
    """The renewing thread waits for the row lock of save_items. When it gets the row, the document is done: no error."""
    claim = claimed(store)
    store.save_cleaned(claim, document(), {})
    with Store(database_url) as renewer:
        locker = hold_texts_lock(database_url)
        try:
            saving = Background(lambda: store.save_items(claim))
            wait_for_lock_waits(database_url, 1)
            renewing = Background(lambda: renewer.renew(claim, LEASE))
            wait_for_lock_waits(database_url, 2)  # the renew waits too
        finally:
            locker.close()
        saving.result()
        renewing.result()
        assert row(database_url, claim.document_id)[0] == "done"
        renewer.renew(claim, LEASE)  # also later
        with pytest.raises(LostLease):
            renewer.renew(Claim(claim.document_id, claim.path, claim.sha256, claim.attempt, claim.token + 1), LEASE)


def test_lease_renewed_after_waiting_for_the_row_has_its_full_length(store, database_url):
    claim = claimed(store)
    with psycopg.connect(database_url) as locker:
        locker.execute("SELECT id FROM documents WHERE id = %s FOR UPDATE", (claim.document_id,))
        renewing = Background(lambda: store.renew(claim, LEASE))
        wait_for_lock_waits(database_url, 1)
        time.sleep(1)
        [(released,)] = sql(database_url, "SELECT clock_timestamp()")
    renewing.result()
    [(until,)] = sql(database_url, "SELECT lease_until FROM documents WHERE id = %s", (claim.document_id,))
    assert (until - released).total_seconds() >= LEASE


def test_lease_judged_by_the_database_clock(store, database_url, monkeypatch):
    """The worker's clock is a day ahead: its lease is still valid until lease_until is moved back in SQL."""
    assert not {"time", "datetime"} & set(vars(store_module))
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 86_400)
    claim = claimed(store)
    with Store(database_url) as other:
        assert other.claim(claim.document_id, "worker-2", LEASE, 3) is None
        assert other.waiting(3) == []
        store.renew(claim, LEASE)
        assert other.claim(claim.document_id, "worker-2", LEASE, 3) is None
        left = sql(database_url, "SELECT extract(epoch FROM lease_until - clock_timestamp()) FROM documents")[0][0]
        assert 50 < left <= LEASE
        expire(database_url, claim.document_id)
        assert other.waiting(3) == [claim.document_id]
        assert other.claim(claim.document_id, "worker-2", LEASE, 3).token == 2


def test_lease_expired_but_not_taken_is_still_valid(store, database_url):
    claim = claimed(store)
    expire(database_url, claim.document_id)
    store.renew(claim, LEASE)
    store.save_cleaned(claim, document(), {})
    store.save_items(claim)
    assert row(database_url, claim.document_id)[0] == "done"


@pytest.mark.parametrize("by", ["claim", "waiting"])
def test_lease_attempts_run_out_without_a_word(store, database_url, by):
    """3 workers crash without reporting anything: the next claim, or waiting, marks the document failed."""
    document_id, _ = store.add_document("in/poison.json", "a" * 64)
    other, _ = store.add_document("in/good.json", "b" * 64)
    for attempt in (1, 2, 3):
        assert store.claim(document_id, f"worker-{attempt}", LEASE, 3).attempt == attempt
        expire(database_url, document_id)
    if by == "claim":
        assert store.claim(document_id, "worker-4", LEASE, 3) is None
    else:
        assert store.waiting(3) == [other]
    status, attempts, _, error = row(database_url, document_id)
    assert (status, attempts) == ("failed", 3)
    assert error == "the worker stopped without a message in attempt 3"
    assert store.waiting(3) == [other] and row(database_url, other)[0] == "queued"


def test_lease_attempts_run_out_after_reported_errors(store, database_url):
    """Every attempt reported an error and asked for a retry: the last reported error stays."""
    document_id, _ = store.add_document("in/a.json", "a" * 64)
    for attempt in (1, 2):
        store.fail(store.claim(document_id, "w", LEASE, 2), f"timeout in attempt {attempt}", retry=True)
    assert store.claim(document_id, "w", LEASE, 2) is None
    assert row(database_url, document_id) == ("failed", 2, 2, "timeout in attempt 2")


def test_waiting_in_order_and_without_locked_rows(store, database_url):
    ids = [store.add_document(f"{i}.json", f"{i:064x}")[0] for i in range(5)]
    running = store.claim(ids[1], "w", LEASE, 3)
    expired = store.claim(ids[3], "w", LEASE, 3)
    expire(database_url, expired.document_id)
    finished_claim = store.claim(ids[4], "w", LEASE, 3)
    store.save_cleaned(finished_claim, document(), {})
    store.save_items(finished_claim)
    assert running and store.waiting(3) == [ids[0], ids[2], ids[3]]
    # A row without attempts left that is locked by a writer is left alone, not failed.
    with psycopg.connect(database_url) as conn:
        conn.execute("SELECT 1 FROM documents WHERE id = %s FOR UPDATE", (ids[3],))
        assert store.waiting(1) == [ids[0], ids[2], ids[3]]
    assert row(database_url, ids[3])[0] == "running"
    assert store.waiting(1) == [ids[0], ids[2]] and row(database_url, ids[3])[0] == "failed"


# ---------- fail and reset ----------


def test_fail_and_reset(store, database_url):
    claim = claimed(store)
    store.save_cleaned(claim, document(), {"pages": 1})
    store.fail(claim, "connection lost", retry=True)
    assert row(database_url, claim.document_id) == ("queued", 1, 1, "connection lost")
    claim = store.claim(claim.document_id, "w", LEASE, 3)
    store.fail(claim, "not a DoclingDocument", retry=False)
    assert row(database_url, claim.document_id) == ("failed", 2, 2, "not a DoclingDocument")
    with pytest.raises(LostLease):
        store.fail(claim, "twice", retry=False)
    assert store.reset(claim.document_id)
    assert row(database_url, claim.document_id)[:3] == ("queued", 0, 2)
    assert store.load_cleaned(claim.document_id) == (document(), {"pages": 1})  # checkpoint kept
    assert sql(database_url, "SELECT lease_owner, lease_until, finished_at FROM documents") == [(None, None, None)]


def ended(url: str, document_id: int) -> tuple:
    """lease_owner, lease_until, and whether there is a finished_at"""
    return sql(url, "SELECT lease_owner, lease_until, finished_at IS NOT NULL FROM documents WHERE id = %s", (document_id,))[0]


def test_lease_and_end_time_after_each_way_to_end(store, database_url):
    claim = claimed(store)
    store.fail(claim, "try again", retry=True)
    assert ended(database_url, claim.document_id) == (None, None, False)
    claim = store.claim(claim.document_id, "worker\x00-1", LEASE, 3)
    assert ended(database_url, claim.document_id)[0] == "worker-1"  # U+0000 is taken out
    store.save_cleaned(claim, document(), {})
    store.save_items(claim)
    assert ended(database_url, claim.document_id) == (None, None, True)
    assert row(database_url, claim.document_id) == ("done", 2, 2, None)  # the error of the first attempt is gone
    failed = claimed(store, "b" * 64)
    store.fail(failed, "no", retry=False)
    assert ended(database_url, failed.document_id) == (None, None, True)
    crashed = claimed(store, "c" * 64)
    expire(database_url, crashed.document_id)
    assert store.claim(crashed.document_id, "worker-2", LEASE, 1) is None  # out of attempts
    assert ended(database_url, crashed.document_id) == (None, None, True)


def test_reset_only_failed(store, database_url):
    queued, _ = store.add_document("q.json", "a" * 64)
    running = claimed(store, "b" * 64)
    done = finished(store, sha="c" * 64)
    assert not store.reset(queued) and not store.reset(running.document_id) and not store.reset(done.document_id)
    assert not store.reset(999)
    assert store.counts() == {"queued": 1, "running": 1, "done": 1, "failed": 0}


def test_stored_error_is_cut(store, database_url):
    claim = claimed(store)
    store.fail(claim, "x" * 5000, retry=True)
    assert len(row(database_url, claim.document_id)[3]) == 2000


# ---------- checkpoint and rows ----------


def test_checkpoint_round_trip(store):
    claim = claimed(store)
    assert store.load_cleaned(claim.document_id) is None
    doc = document()
    store.save_cleaned(claim, doc, {"pages": 1, "unsure_pictures": [1]})
    assert store.load_cleaned(claim.document_id) == (doc, {"pages": 1, "unsure_pictures": [1]})
    store.save_cleaned(claim, document("Second try"), {"pages": 2})  # a repeat replaces it
    assert store.load_cleaned(claim.document_id) == (document("Second try"), {"pages": 2})


def test_rows(store, database_url):
    claim = finished(store)
    found = items(database_url, claim.document_id)
    texts = [t[1:] for t in found["texts"]]
    assert texts == [("#/texts/0", 1, 2, "body", "caption", "Figure 1: Map"), ("#/texts/1", 1, 0, "body", "text", "Words on page one"),
                     ("#/texts/2", 1, 4, "body", "caption", "Table 1: Holes")]  # fmt: skip
    (picture,) = found["pictures"]
    left, top, right, bottom = BOX
    box = [left / W, (H - top) / H, right / W, (H - bottom) / H]
    assert picture[1:] == ("#/pictures/0", 1, 1, "body", "picture", "Figure 1: Map", box)
    (table,) = found["tables"]
    assert table[1:8] == ("#/tables/0", 1, 3, "body", "table", "Table 1: Holes", box)
    assert table[8:] == (2, 2, [
        {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "header": True, "text": "Hole"},
        {"row": 0, "col": 1, "row_span": 1, "col_span": 1, "header": True, "text": "Au"},
        {"row": 1, "col": 0, "row_span": 1, "col_span": 1, "header": False, "text": "DH-1"},
        {"row": 1, "col": 1, "row_span": 1, "col_span": 1, "header": False, "text": "3"},
    ], "Hole | Au\nDH-1 | 3")  # fmt: skip
    assert "base64" not in json.dumps(found, default=str)
    assert row(database_url, claim.document_id)[0] == "done"
    assert sql(database_url, "SELECT lease_owner, lease_until, error, finished_at IS NOT NULL FROM documents") == [(None, None, None, True)]


def test_save_items_without_checkpoint(store, database_url):
    claim = claimed(store)
    with pytest.raises(LookupError, match=f"document {claim.document_id} "):
        store.save_items(claim)
    assert row(database_url, claim.document_id)[0] == "running"
    expire(database_url, claim.document_id)
    assert store.claim(claim.document_id, "worker-2", LEASE, 3)
    with pytest.raises(LostLease):  # the lost lease first
        store.save_items(claim)


def test_save_items_a_second_time(store, database_url):
    claim = finished(store)
    first = items(database_url, claim.document_id)
    sql(database_url, "UPDATE documents SET status = 'running' WHERE id = %s", (claim.document_id,))
    store.save_items(claim)
    assert items(database_url, claim.document_id) == first
    assert sql(database_url, "SELECT count(*) FROM texts") == [(3,)]


def test_error_in_the_middle_of_save_items(store, database_url):
    """One ref twice in the checkpoint, after an earlier good result: the earlier rows all stay, the document stays running, the
    message has no report text, and the Store works on."""
    claim = finished(store)
    first = items(database_url, claim.document_id)
    sql(database_url, "UPDATE documents SET status = 'running' WHERE id = %s", (claim.document_id,))
    doc = document()
    doc["texts"].append({**doc["texts"][1], "text": SECRET})
    store.save_cleaned(claim, doc, {})
    with pytest.raises(psycopg.errors.UniqueViolation) as info:
        store.save_items(claim)
    for shown in (str(info.value), repr(info.value), "".join(traceback.format_exception(info.value))):
        assert SECRET not in shown and "#/texts/1" not in shown
    assert str(info.value) == 'duplicate key value violates unique constraint "texts_pkey"'
    assert items(database_url, claim.document_id) == first
    assert row(database_url, claim.document_id)[0] == "running"
    assert store.counts()["running"] == 1  # the Store works on
    store.save_cleaned(claim, document(), {})
    store.save_items(claim)
    assert items(database_url, claim.document_id) == first


def test_characters_that_postgresql_refuses(store, database_url):
    """U+0000 and lone surrogates are taken out of what goes into rows, not out of the checkpoint. nan survives the checkpoint."""
    bad = "\x00\ud800"
    document_id, _ = store.add_document(f"in/{bad}report{bad}.json", "a" * 64)
    claim = store.claim(document_id, "w", LEASE, 3)
    store.fail(claim, f"broken{bad}: {bad}", retry=True)
    assert row(database_url, document_id)[3] == "broken: "
    claim = store.claim(document_id, "w", LEASE, 3)
    assert claim.path == "in/report.json"
    doc = document(f"Wo{bad}rds")
    doc["texts"][0]["text"] = f"Figure 1{bad}: Map"
    doc["tables"][0]["data"]["table_cells"][2]["text"] = f"DH{bad}-1"
    doc["pictures"][0]["prov"][0]["bbox"]["l"] = float("nan")
    doc[f"key{bad}"] = f"value{bad}"
    store.save_cleaned(claim, doc, {"note": f"a{bad}b", f"k{bad}": float("nan")})
    store.save_items(claim)
    cleaned, summary = store.load_cleaned(document_id)
    assert json.dumps(cleaned) == json.dumps(doc)
    assert summary == {"note": "ab", "k": None}
    found = items(database_url, document_id)
    assert found["texts"][0][-1] == "Figure 1: Map" and found["texts"][1][-1] == "Words"
    assert found["pictures"][0][-2:] == ("Figure 1: Map", None)  # no box with nan in it
    assert found["tables"][0][-2][2]["text"] == "DH-1" and found["tables"][0][-1] == "Hole | Au\nDH-1 | 3"


def test_init_a_second_time_keeps_the_data(store, database_url):
    claim = finished(store)
    with PostgresAnswers(database_url) as answers:
        answers.put("k", Answer("logo", 0.9, "vlm", "m"))
    before = snapshot(database_url, claim.document_id), sql(database_url, "SELECT * FROM model_answers")
    store.init()
    with Store(database_url) as other:
        other.init()
    assert (snapshot(database_url, claim.document_id), sql(database_url, "SELECT * FROM model_answers")) == before


# ---------- connection errors ----------


def leak_free(error: BaseException, *secrets: str) -> None:
    assert error.__context__ is None and error.__cause__ is None
    for shown in (str(error), repr(error), "".join(traceback.format_exception(error))):
        for secret in secrets:
            assert secret not in shown


@pytest.mark.parametrize("case", ["wrong password", "closed port", "bad port", "not a URL", "space", "at sign", "bad database"])
@pytest.mark.parametrize("opener", [Store, PostgresAnswers])
def test_connection_errors_hide_the_password(postgres, case, opener):
    password, port = postgres.password, postgres.url.rsplit(":", 1)[1].split("/")[0]
    fake = "S3cretPart" + password[:6]
    url = {
        "wrong password": f"postgresql://tester:{fake}@127.0.0.1:{port}/postgres",
        "closed port": f"postgresql://tester:{password}@127.0.0.1:{free_port()}/postgres",
        "bad port": f"postgresql://tester:{password}@127.0.0.1:port{port}/postgres",
        "not a URL": f"host=127.0.0.1 port={port} password={password} what",
        "space": f"postgresql://tester:{fake} {password}@127.0.0.1:{port}/postgres",
        "at sign": f"postgresql://tester:{fake}@{password}@127.0.0.1:{port}/postgres",
        "bad database": f"postgresql://tester:{password}@127.0.0.1:{port}/no_such_{fake}",
    }[case]
    with pytest.raises(psycopg.OperationalError) as info:
        opener(url)
    leak_free(info.value, password, fake)
    assert "DATABASE_URL" in str(info.value)


def test_a_terminated_connection(store, database_url):
    """No reconnecting: the error comes now and on every later use; a new Store carries on."""
    store.add_document("a.json", "a" * 64)
    others = "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
    sql(database_url, others)
    for _ in range(2):
        with pytest.raises(psycopg.OperationalError) as info:
            store.counts()
        leak_free(info.value, database_url.split("@")[0])
    with Store(database_url) as other:
        assert other.counts()["queued"] == 1
        assert other.add_document("b.json", "b" * 64) == (2, True)


def test_other_errors_without_detail(store, database_url):
    """A query error shows its primary message only: DETAIL and CONTEXT would show the failing row."""
    sql(database_url, f"INSERT INTO documents (path, sha256) VALUES ('{SECRET}', 'x')")
    sql(database_url, "ALTER TABLE documents ADD CONSTRAINT short_path CHECK (length(path) < 20) NOT VALID")
    with pytest.raises(psycopg.errors.CheckViolation) as info:
        store.add_document(SECRET, "x")  # the update of the known row breaks the check
    leak_free(info.value, SECRET)
    assert store.counts()["queued"] == 1


# ---------- remembered answers ----------


def test_answers_round_trip(store, database_url):
    answer = Answer("header_footer", 0.1 + 0.2, "frontier", "some-model")
    with PostgresAnswers(database_url) as answers, PostgresAnswers(database_url) as other:
        assert answers.get("k1") is None
        answers.put("k1", answer)
        assert other.get("k1") == answer and other.get("k1").confidence == 0.1 + 0.2  # seen at once by another connection
        answers.put("k1", Answer("none", 0.5, "vlm", "other-model"))  # put twice: the first stays
        assert answers.get("k1") == answer
    with PostgresAnswers(database_url) as later:
        assert later.get("k1") == answer  # kept after closing
    assert sql(database_url, "SELECT count(*) FROM model_answers") == [(1,)]


# ---------- command line ----------


def run_cli(url: str | None) -> subprocess.CompletedProcess:
    """python -m src.storage init in a process of its own, with DATABASE_URL in the environment and .env never read."""
    code = ("import functools, runpy; from src.config import Settings; "
            "Settings.load = functools.partial(Settings.load.__func__, Settings, env_file=None); "
            "runpy.run_module('src.storage', run_name='__main__', alter_sys=True)")  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"} | ({"DATABASE_URL": url} if url else {})
    return subprocess.run([sys.executable, "-c", code, "init"], check=False, cwd=REPO, env=env, capture_output=True, text=True, timeout=60)


def test_cli_init(database_url):
    for _ in range(2):
        done = run_cli(database_url)
        assert done.returncode == 0, done.stderr
        assert done.stdout.startswith("database ready") and done.stderr == ""
    assert sql(database_url, "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'") == [(6,)]


def test_cli_connection_error_is_one_line(postgres):
    url = f"postgresql://tester:{postgres.password}@127.0.0.1:{free_port()}/postgres"
    done = run_cli(url)
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.count("\n") == 1 and done.stderr.startswith("database error: could not connect")
    assert postgres.password not in done.stderr and "Traceback" not in done.stderr


def test_cli_without_database_url():
    done = run_cli(None)
    assert done.returncode == 1 and "DATABASE_URL is not set" in done.stderr and "Traceback" not in done.stderr


def test_cli_in_process(database_url, monkeypatch, capsys):
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls, *a, **k: cls(database_url=database_url)))
    cli.main(["init"])
    assert capsys.readouterr().out.startswith("database ready")


# ---------- a large document ----------


def large_document(pages: int = 1000, texts_per_page: int = 10, image_bytes: int = 7000) -> dict:
    """A picture with random image bytes, a caption, a table and many texts on every page."""
    rng = random.Random(1)
    words = ["drill", "hole", "assay", "gold", "copper", "sample", "depth", "metre", "grade", "zone", "ore", "core", "vein"]
    sizes = {str(p): {"size": {"width": W, "height": H}, "page_no": p} for p in range(1, pages + 1)}
    doc = {"schema_name": "DoclingDocument", "body": {"self_ref": "#/body", "children": []}, "groups": [], "texts": [], "pictures": [],
           "tables": [], "pages": sizes}  # fmt: skip

    def prov(page: int) -> list[dict]:
        box = {"l": 50.0, "t": 700.0, "r": 500.0, "b": 600.0, "coord_origin": "BOTTOMLEFT"}
        return [{"page_no": page, "bbox": box, "charspan": [0, 0]}]

    def text(page: int, label: str, content: str, parent: str) -> str:
        ref = f"#/texts/{len(doc['texts'])}"
        doc["texts"].append({"self_ref": ref, "parent": {"$ref": parent}, "children": [], "content_layer": "body", "label": label,
                             "prov": prov(page), "orig": content, "text": content})  # fmt: skip
        return ref

    for page in range(1, pages + 1):
        picture = f"#/pictures/{len(doc['pictures'])}"
        caption = text(page, "caption", f"Figure {page}: Map of zone {page}", picture)
        image = base64.b64encode(rng.randbytes(image_bytes)).decode()
        doc["pictures"].append({"self_ref": picture, "parent": {"$ref": "#/body"}, "children": [{"$ref": caption}],
                                "content_layer": "body", "label": "picture", "prov": prov(page), "captions": [{"$ref": caption}],
                                "references": [], "footnotes": [],
                                "image": {"mimetype": "image/png", "dpi": 72, "uri": "data:image/png;base64," + image}})  # fmt: skip
        table = f"#/tables/{len(doc['tables'])}"
        cells = [["Hole", "From", "To", "Au"], *[[f"DH-{page}-{r}", str(r), str(r + 1), f"{rng.random():.2f}"] for r in range(3)]]
        doc["tables"].append({"self_ref": table, "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
                              "label": "table", "prov": prov(page), "captions": [], "references": [], "footnotes": [],
                              "data": table_data(cells)})  # fmt: skip
        body = [text(page, "text", " ".join(rng.choices(words, k=40)), "#/body") for _ in range(texts_per_page)]
        doc["body"]["children"] += [{"$ref": ref} for ref in [*body[:5], picture, table, *body[5:]]]
    return doc


def test_large_document(store, database_url):
    doc = large_document()
    size = len(json.dumps(doc))
    claim = claimed(store)
    start = time.perf_counter()
    store.save_cleaned(claim, doc, {"pages": 1000})
    saved = time.perf_counter()
    store.save_items(claim)
    stored = time.perf_counter()
    loaded, _ = store.load_cleaned(claim.document_id)
    loaded_at = time.perf_counter()
    assert loaded == doc
    counts = {t: sql(database_url, f"SELECT count(*), count(position) FROM {t}")[0] for t in ("texts", "pictures", "tables")}
    assert counts == {"texts": (11_000, 11_000), "pictures": (1000, 1000), "tables": (1000, 1000)}
    checkpoint = sql(database_url, "SELECT length(document) FROM cleaned_documents")[0][0]
    print(f"\nlarge document: {size / 1e6:.1f} MB of JSON, checkpoint {checkpoint / 1e6:.1f} MB, rows {counts}; "
          f"save_cleaned {saved - start:.2f} s, save_items {stored - saved:.2f} s, load_cleaned {loaded_at - stored:.2f} s")  # fmt: skip
