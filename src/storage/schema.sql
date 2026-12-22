-- The tables of src/storage, for PostgreSQL 14 and later. Store.init() runs this file; every statement is safe to repeat.

-- One row per input file. status: queued -> running -> done, or failed.
-- claims: +1 on every claim and never reset, so it is the fencing token. attempts is set back to 0 by a reset.
CREATE TABLE IF NOT EXISTS documents (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    path        text NOT NULL,
    sha256      text NOT NULL UNIQUE,
    status      text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts    int NOT NULL DEFAULT 0,
    claims      int NOT NULL DEFAULT 0,
    lease_owner text,
    lease_until timestamptz,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,
    finished_at timestamptz
);

-- The checkpoint: the cleaned document as gzip JSON, the only place with the image bytes. It stays after done.
CREATE TABLE IF NOT EXISTS cleaned_documents (
    document_id bigint PRIMARY KEY REFERENCES documents (id) ON DELETE CASCADE,
    document    bytea NOT NULL,
    summary     jsonb NOT NULL,
    saved_at    timestamptz NOT NULL DEFAULT now()
);

-- The cleaned document as rows. position: reading order over all three tables, NULL if the item isn't in the body's tree.
CREATE TABLE IF NOT EXISTS texts (
    document_id   bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ref           text NOT NULL,
    page          int,
    position      int,
    content_layer text,
    label         text,
    text          text,
    PRIMARY KEY (document_id, ref)
);

-- box: left, top, right, bottom as fractions of the page, from its top left.
CREATE TABLE IF NOT EXISTS pictures (
    document_id   bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ref           text NOT NULL,
    page          int,
    position      int,
    content_layer text,
    label         text,
    caption       text,
    box           double precision[],
    PRIMARY KEY (document_id, ref)
);

-- cells: [{row, col, row_span, col_span, header, text}]. text: a line per row, cells joined with " | ".
CREATE TABLE IF NOT EXISTS tables (
    document_id   bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ref           text NOT NULL,
    page          int,
    position      int,
    content_layer text,
    label         text,
    caption       text,
    box           double precision[],
    num_rows      int,
    num_cols      int,
    cells         jsonb,
    text          text,
    PRIMARY KEY (document_id, ref)
);

-- Answers of the cascade's models, so that no model is asked (or paid) twice for the same question. key: see src/cascade.
CREATE TABLE IF NOT EXISTS model_answers (
    key        text PRIMARY KEY,
    tier       text NOT NULL,
    model      text NOT NULL,
    label      text NOT NULL,
    confidence double precision NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
-- A caption that the model read from the page. Added later, so not in the statement above.
ALTER TABLE model_answers ADD COLUMN IF NOT EXISTS text text NOT NULL DEFAULT '';
