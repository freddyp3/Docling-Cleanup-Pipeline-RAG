"""The documents in PostgreSQL: who is working on each, the checkpoint of the cleaned document, and the result as rows.

A worker claims a document and gets a lease that ends at a time of the database's clock, never its own. Every write checks, in
the same transaction, that the row is still running under the claim's token (documents.claims, +1 per claim and never reset), so a
worker that was presumed dead and wakes up can't overwrite anything. A Store is one connection in autocommit mode, every write is
one explicit transaction: if it fails it is rolled back at once and the Store can be used again. There is no reconnecting: a lost
connection raises psycopg.OperationalError and the caller opens a new Store. One Store per thread.

Error messages never show the database URL or report text: see connect() and plain_errors().
"""

from __future__ import annotations

import functools
import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self, TypeVar

import psycopg
from psycopg.types.json import Jsonb

from src.cascade.types import Answer

from . import rows

SCHEMA = Path(__file__).with_name("schema.sql")
STATUSES = ("queued", "running", "done", "failed")
MAX_ERROR = 2000  # characters of a stored error
INIT_LOCK = 4_242_017  # any number, the same in every process: two CREATE TABLE IF NOT EXISTS at the same time can fail
CONNECT_FAILED = "could not connect to the database: check DATABASE_URL (host, port, user, password and database name)"
# A row that can be claimed: queued, or running with a lease that is over by the database's clock.
CLAIMABLE = "(status = 'queued' OR (status = 'running' AND lease_until < clock_timestamp()))"
# A row without attempts left becomes failed. A running one was given up by a worker that stopped without a word.
EXHAUSTED = """
    UPDATE documents SET status = 'failed', lease_owner = NULL, lease_until = NULL, finished_at = clock_timestamp(),
        error = CASE WHEN status = 'running' THEN format('the worker stopped without a message in attempt %%s', attempts)
                     ELSE coalesce(error, format('no attempts left after %%s', attempts)) END
    WHERE id IN ({ids})
"""
F = TypeVar("F", bound=Callable)


class LostLease(Exception):
    """The document was claimed by someone else, or is no longer running under this claim. Throw the result away."""


@dataclass(frozen=True)
class Claim:
    """A worker's right to one document. token: documents.claims at the time of the claim, checked by every write."""

    document_id: int
    path: str
    sha256: str
    attempt: int
    token: int


def connect(database_url: str) -> psycopg.Connection:
    """An autocommit connection that gives up on a dead host after 10 s, and on a dead connection after about a minute.

    Any failure becomes one fixed message: a malformed URL gives a ProgrammingError that shows the whole URL, password included,
    and an unescaped @ in the password puts half of it into the host name. Raised outside the except block, so that the original
    isn't kept as __context__ either."""
    failed = False
    try:
        conn = psycopg.connect(
            database_url, autocommit=True, connect_timeout=10, client_encoding="utf8",
            keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3,
        )  # fmt: skip
    except (psycopg.Error, UnicodeError):
        failed = True
    if failed:
        raise psycopg.OperationalError(CONNECT_FAILED)
    return conn


def plain_errors(method: F) -> F:
    """psycopg errors are raised again with the same class, but only their primary message: DETAIL and CONTEXT show the failing
    row, i.e. report text. Without a primary message: the text of an OperationalError (a lost connection), else the class name."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except psycopg.Error as e:
            text = e.diag.message_primary or (str(e) if isinstance(e, psycopg.OperationalError) else type(e).__name__)
            error = type(e)(text)
        raise error

    return wrapper  # type: ignore[return-value]


class Store:
    """One psycopg connection to the database of database_url; a context manager."""

    def __init__(self, database_url: str):
        self.conn = connect(database_url)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    @plain_errors
    def init(self) -> None:
        """Creates the tables that are missing; safe to repeat, also from several processes at once."""
        with self.conn.transaction():
            self.conn.execute("SELECT pg_advisory_xact_lock(%s)", (INIT_LOCK,))
            self.conn.execute(SCHEMA.read_text(encoding="utf-8"))

    @plain_errors
    def add_document(self, path: str, sha256: str) -> tuple[int, bool]:
        """The document's id, and whether it is new. A known one that is queued or failed gets the new path: its folder may have
        moved. One that is running or done keeps its path."""
        with self.conn.transaction():
            row = self.conn.execute(
                """INSERT INTO documents (path, sha256) VALUES (%s, %s)
                   ON CONFLICT (sha256) DO UPDATE
                   SET path = CASE WHEN documents.status IN ('queued', 'failed') THEN excluded.path ELSE documents.path END
                   RETURNING id, xmax = 0""",
                (rows.strip(path), sha256),
            ).fetchone()
        return row[0], row[1]

    @plain_errors
    def claim(self, document_id: int, worker: str, lease_s: float, max_attempts: int) -> Claim | None:
        """The document, if it is queued or its lease is over, and it has attempts left. None if someone else has it (also while
        its row is locked), if it is done, or if it ran out of attempts: then it is marked failed here, also when every try ended
        in a crash that nobody reported."""
        with self.conn.transaction():
            row = self.conn.execute(
                f"SELECT attempts FROM documents WHERE id = %s AND {CLAIMABLE} FOR UPDATE SKIP LOCKED", (document_id,)
            ).fetchone()
            if row is None:
                return None
            if row[0] >= max_attempts:
                self.conn.execute(EXHAUSTED.format(ids="%s"), (document_id,))
                return None
            path, sha256, attempt, token = self.conn.execute(
                """UPDATE documents SET status = 'running', attempts = attempts + 1, claims = claims + 1, lease_owner = %s,
                       lease_until = clock_timestamp() + make_interval(secs => %s), started_at = clock_timestamp(),
                       finished_at = NULL
                   WHERE id = %s RETURNING path, sha256, attempts, claims""",
                (rows.strip(worker), float(lease_s), document_id),
            ).fetchone()
        return Claim(document_id, path, sha256, attempt, token)

    @plain_errors
    def renew(self, claim: Claim, lease_s: float) -> None:
        """The lease ends lease_s from now. A document that this same claim has already finished is fine: the renewing thread may
        have waited for the lock of save_items, and must not report a loss after a success."""
        with self.conn.transaction():
            # Get the lock first: PostgreSQL works out the new lease_until before it waits for a lock, so it would be too early.
            self.conn.execute("SELECT id FROM documents WHERE id = %s FOR UPDATE", (claim.document_id,))
            renewed = self.conn.execute(
                """UPDATE documents SET lease_until = clock_timestamp() + make_interval(secs => %s)
                   WHERE id = %s AND claims = %s AND status = 'running' RETURNING id""",
                (float(lease_s), claim.document_id, claim.token),
            ).fetchone()
            if renewed is None and not self._finished(claim):
                raise LostLease(f"document {claim.document_id}")

    @plain_errors
    def save_cleaned(self, claim: Claim, cleaned: dict, summary: dict) -> None:
        """The checkpoint: the cleaned document exactly as it is (ASCII JSON keeps U+0000, lone surrogates and nan), gzip level 1,
        because most of it is base64 images and level 6 takes twice as long for 4 % less. The summary is stripped for jsonb."""
        data = gzip.compress(json.dumps(cleaned).encode("ascii"), compresslevel=1)
        with self.conn.transaction():
            self._lock(claim)
            self.conn.execute(
                """INSERT INTO cleaned_documents (document_id, document, summary) VALUES (%s, %s, %s)
                   ON CONFLICT (document_id) DO UPDATE SET document = excluded.document, summary = excluded.summary, saved_at = now()""",
                (claim.document_id, data, Jsonb(rows.strip(summary))),
            )

    @plain_errors
    def load_cleaned(self, document_id: int) -> tuple[dict, dict] | None:
        """The checkpoint's document and summary, or None if there is none."""
        row = self.conn.execute("SELECT document, summary FROM cleaned_documents WHERE document_id = %s", (document_id,)).fetchone()
        return None if row is None else (json.loads(gzip.decompress(row[0])), row[1])

    @plain_errors
    def save_items(self, claim: Claim) -> None:
        """The checkpoint as rows, and the document done: all in one transaction, so it has all its rows or none. The old rows are
        deleted first, so a second run gives the same rows. No checkpoint: LookupError (a lost lease is reported first)."""
        with self.conn.transaction():
            self._lock(claim)
            row = self.conn.execute("SELECT document FROM cleaned_documents WHERE document_id = %s", (claim.document_id,)).fetchone()
            if row is None:
                raise LookupError(f"document {claim.document_id} has no checkpoint")
            doc = json.loads(gzip.decompress(row[0]))
            order = rows.positions(doc)
            tables = {
                "texts": (rows.TEXT_COLUMNS, rows.text_rows(doc, order)),
                "pictures": (rows.PICTURE_COLUMNS, rows.picture_rows(doc, order)),
                "tables": (rows.TABLE_COLUMNS, [(*r[:-2], Jsonb(r[-2]), r[-1]) for r in rows.table_rows(doc, order)]),
            }
            for table, (columns, found) in tables.items():
                self.conn.execute(f"DELETE FROM {table} WHERE document_id = %s", (claim.document_id,))
                with self.conn.cursor() as cursor, cursor.copy(f"COPY {table} (document_id, {', '.join(columns)}) FROM STDIN") as copy:
                    for r in found:
                        copy.write_row((claim.document_id, *r))
            self.conn.execute(
                """UPDATE documents SET status = 'done', lease_owner = NULL, lease_until = NULL, error = NULL,
                       finished_at = clock_timestamp()
                   WHERE id = %s""",
                (claim.document_id,),
            )

    @plain_errors
    def fail(self, claim: Claim, error: str, retry: bool) -> None:
        """retry: back to queued, for another attempt. Else failed. The error is stripped and cut at MAX_ERROR characters."""
        with self.conn.transaction():
            failed = self.conn.execute(
                """UPDATE documents SET status = %s, error = %s, lease_owner = NULL, lease_until = NULL,
                       finished_at = CASE WHEN %s THEN NULL ELSE clock_timestamp() END
                   WHERE id = %s AND claims = %s AND status = 'running' RETURNING id""",
                ("queued" if retry else "failed", rows.strip(error)[:MAX_ERROR], retry, claim.document_id, claim.token),
            ).fetchone()
            if failed is None:
                raise LostLease(f"document {claim.document_id}")

    @plain_errors
    def waiting(self, max_attempts: int) -> list[int]:
        """Ids of the documents that can be claimed, in order. Those without attempts left are marked failed first: nobody would
        send a message for them, and sending one only to fail it is a detour. Rows locked by someone else are left alone."""
        with self.conn.transaction():
            self.conn.execute(
                EXHAUSTED.format(ids=f"SELECT id FROM documents WHERE attempts >= %s AND {CLAIMABLE} FOR UPDATE SKIP LOCKED"),
                (max_attempts,),
            )
            found = self.conn.execute(f"SELECT id FROM documents WHERE {CLAIMABLE} ORDER BY id").fetchall()
        return [r[0] for r in found]

    @plain_errors
    def reset(self, document_id: int) -> bool:
        """A failed document back to queued, with all its attempts. The checkpoint stays. False if it isn't failed."""
        with self.conn.transaction():
            row = self.conn.execute(
                """UPDATE documents SET status = 'queued', attempts = 0, lease_owner = NULL, lease_until = NULL, finished_at = NULL
                   WHERE id = %s AND status = 'failed' RETURNING id""",
                (document_id,),
            ).fetchone()
        return row is not None

    @plain_errors
    def counts(self) -> dict[str, int]:
        """Documents per status, all four, 0 included."""
        found = dict(self.conn.execute("SELECT status, count(*) FROM documents GROUP BY status").fetchall())
        return {status: found.get(status, 0) for status in STATUSES}

    def _lock(self, claim: Claim) -> None:
        """Locks the document's row until the end of the transaction, if it is still running under this claim; else LostLease.
        Nobody can take the document over between this check and the commit. An expired lease that nobody took is still valid."""
        row = self.conn.execute(
            "SELECT id FROM documents WHERE id = %s AND claims = %s AND status = 'running' FOR UPDATE",
            (claim.document_id, claim.token),
        ).fetchone()
        if row is None:
            raise LostLease(f"document {claim.document_id}")

    def _finished(self, claim: Claim) -> bool:
        """Done by this same claim: no later claim, since every claim raises the token."""
        row = self.conn.execute(
            "SELECT id FROM documents WHERE id = %s AND claims = %s AND status = 'done'", (claim.document_id, claim.token)
        ).fetchone()
        return row is not None


class PostgresAnswers:
    """The cascade's AnswerStore in the table model_answers. Its own connection, so that an answer is committed at once, also in
    the middle of a document: a crash after it doesn't pay for the same question again. A context manager."""

    def __init__(self, database_url: str):
        self.conn = connect(database_url)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    @plain_errors
    def get(self, key: str) -> Answer | None:
        row = self.conn.execute("SELECT label, confidence, tier, model, text FROM model_answers WHERE key = %s", (key,)).fetchone()
        return None if row is None else Answer(*row)

    @plain_errors
    def put(self, key: str, answer: Answer) -> None:
        """The first answer for a key stays: the same key means the same question."""
        self.conn.execute(
            "INSERT INTO model_answers (key, tier, model, label, confidence, text) VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (key) DO NOTHING",
            (key, answer.tier, answer.model, answer.label, answer.confidence, rows.strip(answer.text)),
        )
