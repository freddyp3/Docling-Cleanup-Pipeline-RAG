# Workers

Runs the pipeline on many documents at once, and puts the results into PostgreSQL. Celery workers take documents from a queue in Redis. If a worker is killed, its document continues from the last checkpoint.

```
enqueue FOLDER  -> a row per document in PostgreSQL, a message with its id in Redis
worker          -> claim -> clean() -> checkpoint -> rows (texts, pictures, tables) -> done
```

## Run

Needs PostgreSQL and Redis. Copy `.env.example` to `.env` and fill in both URLs.

```bash
python -m src.storage init                       # creates the tables, safe to repeat
python -m src.workers start --concurrency 4      # a worker; --beat also runs `recover` every minute (one worker only)
python -m src.workers enqueue FOLDER_OR_FILE     # raw Docling JSONs; known documents aren't sent again
python -m src.workers status                     # documents per status, and the ids of the failed ones
python -m src.workers recover                    # after a crash, or if Redis lost its messages
python -m src.workers retry ID                   # a failed document again
```

If the PDF of a report is next to its JSON with the same name (`report.json`, `report.pdf`), its text is used for [captions that Docling didn't read well](../captioning/README.md). That needs `pdftotext` from poppler on every worker. Put the PDF there before you enqueue: a document is known by its JSON, so one that is done isn't cleaned again when a PDF is added later.

Every worker must be able to read the files at the path they were enqueued from. If a model of the [cascade](../cascade/README.md) is switched on in `.env`, the workers use it: both are off by default.

## What happens when something breaks

| | |
|---|---|
| A worker is killed | Its lease on the document ends after `LEASE_S`. Then `recover` sends the document again, and it continues from the checkpoint. |
| Redis loses its messages | `recover` sends everything that isn't finished. The database knows what is waiting, not Redis. |
| PostgreSQL is away for a moment | The worker waits and repeats the step. |
| Redis restarts | The worker finishes its document and connects again. |
| The same message arrives twice | The second one is skipped. |
| A worker wakes up after losing its lease | It can't write any more: every write checks the number of the claim. |
| A document crashes its worker every time | `failed` after `MAX_ATTEMPTS`. The others go on. |
| The file changed, or isn't a DoclingDocument | `failed` at once. |

Two things to know when you run it for real:

- Let the supervisor (systemd, Docker, ...) always restart the worker, not only on failure: Celery's exit code is 0 even after an error.
- Ctrl-C or SIGTERM once lets the running documents finish. A second one stops them, which counts as an attempt.

Logs show document ids, never paths, report text or passwords. Celery prints the host and port of Redis.

## Tables

`documents` (status, attempts, lease), `cleaned_documents` (the checkpoint: the whole cleaned JSON, and the summary), `texts`, `pictures`, `tables` (one row per item, with page and reading position), `model_answers` (the cascade's answers). All in `src/storage/schema.sql`.

## Code

`app.py`: Celery's options. `transport.py`: keeps a worker alive when Redis restarts. `tasks.py`: the work on one document, and sending. `__main__.py`: the commands. `src/storage/store.py`: all the SQL. The tests start their own PostgreSQL and Redis, and are skipped if these aren't installed: `tests/test_workers*.py`, `tests/test_storage*.py`.
