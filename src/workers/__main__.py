"""CLI for the workers.

python -m src.workers enqueue FOLDER_OR_FILE            # adds the Docling JSONs to the database and sends the new ones
python -m src.workers start [--concurrency N] [--beat]  # a Celery worker; --beat: also run recover every minute, in one worker only
python -m src.workers recover                           # sends what is waiting again: after a crash, or if Redis lost its messages
python -m src.workers retry ID                          # a failed document again, from its last checkpoint
python -m src.workers status                            # documents per status, and the ids of the failed ones

DATABASE_URL and REDIS_URL come from the environment or .env (see src/config.py). The tables must exist: python -m src.storage init.
The output shows numbers and document ids, never a path or a URL. An error is one line, and exit code 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlsplit

import kombu.exceptions
import psycopg
import redis

from src.config import Settings
from src.storage.store import Store, plain_errors

from . import app as workers
from . import tasks

MAX_IDS = 20  # failed documents that status lists


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    settings = workers.configure(workers.load_settings())
    check_redis_url(settings.need("redis_url"))
    message = None
    try:
        run(args, settings)
    except psycopg.Error as e:  # its text has no URL and no report text: see store.py
        message = " ".join(f"database error: {e}".split())
    except (kombu.exceptions.KombuError, redis.RedisError) as e:  # its text names the host
        message = (f"Redis error ({type(e).__name__}): check REDIS_URL and that Redis is running. "
                   "Documents that weren't sent wait in the database: use recover")  # fmt: skip
    if message:  # outside the except block: no traceback, and nothing of the original
        raise SystemExit(message)


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.workers", description="Sends documents to the workers, and runs a worker.")
    commands = parser.add_subparsers(dest="command", required=True)
    enqueue = commands.add_parser("enqueue", help="add documents to the database and send the new ones")
    enqueue.add_argument("target", type=Path, metavar="FOLDER_OR_FILE", help="a Docling JSON, or a folder with them")
    start = commands.add_parser("start", help="start a worker")
    start.add_argument("--concurrency", type=positive, metavar="N", help="documents at the same time (default: one per CPU core)")
    start.add_argument("--beat", action="store_true", help="also run recover every minute; for one worker only")
    commands.add_parser("recover", help="send again what is waiting in the database")
    retry = commands.add_parser("retry", help="a failed document again, from its last checkpoint")
    retry.add_argument("id", type=int, metavar="ID")
    commands.add_parser("status", help="documents per status, and the ids of the failed ones")
    return parser.parse_args(argv)


def positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def check_redis_url(url: str) -> None:
    """SystemExit if it is malformed. Celery's own error would be a traceback, and with an unescaped / or # in the password it
    shows a part of it."""
    try:
        parts = urlsplit(url)
        _ = parts.port  # ValueError if it is no number
        valid = parts.scheme in ("redis", "rediss") and (parts.path.strip("/") or "0").isdecimal()
    except ValueError:
        valid = False
    if not valid:
        raise SystemExit("REDIS_URL is not valid: it must look like redis://:PASSWORD@HOST:PORT/0, with special characters escaped")


def run(args: argparse.Namespace, settings: Settings) -> None:
    if args.command == "enqueue":
        new, known = enqueue(args.target, settings)
        print(f"{new} new {plural(new)} sent, {known} already known")
    elif args.command == "start":
        workers.app.worker_main(workers.worker_argv(args.concurrency, args.beat))
    elif args.command == "recover":
        sent = len(tasks.recover(settings))
        print(f"{sent} {plural(sent)} sent again")
    elif args.command == "retry":
        if not tasks.retry_failed(args.id, settings):
            raise SystemExit(f"document {args.id} has not failed")
        print(f"document {args.id} queued again")
    else:
        status(settings)


def enqueue(target: Path, settings: Settings) -> tuple[int, int]:
    """tasks.enqueue(), without the path in the error of a folder that can't be read."""
    try:
        return tasks.enqueue(target, settings)
    except OSError as e:
        kind = type(e).__name__
    raise SystemExit(f"the file or folder can't be read ({kind})")


def status(settings: Settings) -> None:
    with Store(settings.need("database_url")) as store:
        counts = store.counts()
        failed = failed_ids(store)
    for name, count in counts.items():
        print(f"{name:<8}{count}")
    if failed:
        first = f"first {MAX_IDS} " if counts["failed"] > len(failed) else ""
        print(f"{first}failed documents: {', '.join(map(str, failed))}")


@plain_errors
def failed_ids(store: Store) -> list[int]:
    found = store.conn.execute("SELECT id FROM documents WHERE status = 'failed' ORDER BY id LIMIT %s", (MAX_IDS,)).fetchall()
    return [document_id for (document_id,) in found]


def plural(count: int) -> str:
    return "document" if count == 1 else "documents"


if __name__ == "__main__":
    main()
