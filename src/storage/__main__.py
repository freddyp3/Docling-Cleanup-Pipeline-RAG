"""CLI for the database.

python -m src.storage init      # creates the tables that are missing in the database of DATABASE_URL; safe to repeat

DATABASE_URL comes from the environment or .env (see src/config.py). An error is one line without the URL, and exit code 1.
"""

from __future__ import annotations

import argparse

import psycopg

from src.config import Settings

from .store import Store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.storage", description="Creates the tables of the pipeline in PostgreSQL.")
    parser.add_argument("command", choices=["init"])
    parser.parse_args(argv)
    url = Settings.load().need("database_url")
    message = None
    try:
        with Store(url) as store:
            store.init()
    except psycopg.Error as e:  # its text has no URL and no report text: see store.py
        message = " ".join(f"database error: {e}".split())
    if message:  # outside the except block: no traceback, and nothing of the original
        raise SystemExit(message)
    print("database ready: documents, cleaned_documents, texts, pictures, tables, model_answers")


if __name__ == "__main__":
    main()
