"""The Celery app: its fixed options, and the settings that this process works with.

Importing this reads no .env and connects to nothing. The command line calls configure(load_settings()) before it starts a
worker or sends a message.

A worker's child processes must work with the same settings, without reading .env again. A forked child has them already. On macOS
billiard starts a new Python instead, which only gets a pickled copy of the app: the settings travel in its options, through a
pipe, and configure_child() takes them out.

A message holds only a document id. It is acknowledged after the work, so it is delivered at least once: every step may run
twice (see tasks.py). There is no result backend, because the result is in PostgreSQL.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from celery import Celery, current_app, signals

from src.config import Settings

from . import transport

QUEUE = "documents"
MIN_VISIBILITY_S = 3600
RECOVER_EVERY_S = 60.0
SETTINGS_KEY = "pipeline_settings"  # the option of the app that holds the Settings

CONFIG = {
    "include": ["src.workers.tasks"],
    "task_default_queue": QUEUE,
    "task_ignore_result": True,
    # JSON only: a pickle message could run any code.
    "task_serializer": "json",
    "result_serializer": "json",
    "event_serializer": "json",
    "accept_content": ["json"],
    # One document at a time, and its message is only gone when the work is over, also if the process is killed.
    "task_acks_late": True,
    "task_reject_on_worker_lost": True,
    "worker_prefetch_multiplier": 1,
    # The heartbeat renews the lease of a clean() that hangs, so something else has to end it. For recovery it is a crash.
    "task_time_limit": 2 * 3600,
    # The result goes to PostgreSQL, so a document is finished even while Redis is away.
    "worker_cancel_long_running_tasks_on_connection_loss": False,
    "broker_connection_retry_on_startup": True,
    # Only used by a worker that is started with --beat. An unread message expires, or a busy worker would collect them.
    "beat_schedule": {
        "recover": {"task": "src.workers.recover_documents", "schedule": RECOVER_EVERY_S, "options": {"expires": RECOVER_EVERY_S}}
    },
}

transport.install()
app = Celery("src.workers")
app.conf.update(CONFIG)
_settings: Settings | None = None


def load_settings() -> Settings:
    """From the environment and .env. The only place in src/workers that reads them."""
    return Settings.load()


def configure(settings: Settings) -> Settings:
    """Points the app to the Redis of these settings, and keeps them for the tasks. SystemExit if a URL isn't set.

    Redis gives a message that wasn't acknowledged to another worker after the visibility timeout. That is longer than the lease,
    so the document can be claimed again by then."""
    global _settings
    settings.need("database_url")
    app.conf.update(
        broker_url=settings.need("redis_url"),
        broker_transport_options={"visibility_timeout": max(MIN_VISIBILITY_S, 4 * settings.lease_s)},
        **{SETTINGS_KEY: settings},
    )
    _settings = settings
    return settings


def settings() -> Settings:
    if _settings is None:
        raise RuntimeError("the workers aren't configured: call configure() first")
    return _settings


@signals.worker_process_init.connect
def configure_child(**_) -> None:
    """In a child that is a new Python, the current app is the pickled copy, and the app of this module isn't configured yet."""
    if _settings is None and (given := current_app.conf.get(SETTINGS_KEY)) is not None:
        configure(given)


def worker_argv(concurrency: int | None = None, beat: bool = False) -> list[str]:
    """The arguments for app.worker_main(). concurrency: None is one process per CPU core. beat: also run recover every minute."""
    argv = ["worker", "--loglevel", "INFO"]
    if concurrency is not None:
        argv += ["--concurrency", str(concurrency)]
    if beat:  # its file goes to the temp folder instead of the current one, one per worker because it is locked
        argv += ["--beat", "--schedule", str(Path(tempfile.gettempdir()) / f"src-workers-beat-{os.getpid()}")]
    return argv


def queue_length() -> int:
    """Messages that no worker has taken yet."""
    with app.connection_for_read() as connection, connection.channel() as channel:
        return channel.queue_declare(QUEUE).message_count
