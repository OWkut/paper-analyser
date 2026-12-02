"""PostgreSQL: everything that isn't a vector — paper records and question/answer history."""
import os

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id          TEXT PRIMARY KEY,   -- content hash; also the prefix of the paper's chunk ids in Chroma
    filename    TEXT NOT NULL,
    title       TEXT,
    authors     TEXT,
    pages       INT  NOT NULL,
    chunks      INT  NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE papers ADD COLUMN IF NOT EXISTS category TEXT,
                   ADD COLUMN IF NOT EXISTS subcategory TEXT;
CREATE TABLE IF NOT EXISTS queries (
    id       BIGSERIAL PRIMARY KEY,
    question TEXT  NOT NULL,
    answer   TEXT  NOT NULL,
    sources  JSONB NOT NULL,
    model    TEXT  NOT NULL,
    asked_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS settings (
    name  TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notes (
    id         BIGSERIAL PRIMARY KEY,
    body       TEXT NOT NULL,
    paper_id   TEXT   REFERENCES papers(id)  ON DELETE SET NULL,
    query_id   BIGINT REFERENCES queries(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def connect():
    # shortcut: one connection per call, no pool; add psycopg_pool if request volume grows.
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)


def init():
    with connect() as conn:
        conn.execute(SCHEMA)


def save_paper(p: dict):
    with connect() as conn:
        conn.execute(
            """INSERT INTO papers (id, filename, title, authors, pages, chunks, category, subcategory)
               VALUES (%(id)s, %(filename)s, %(title)s, %(authors)s, %(pages)s, %(chunks)s,
                       %(category)s, %(subcategory)s)
               ON CONFLICT (id) DO UPDATE SET filename = EXCLUDED.filename, chunks = EXCLUDED.chunks,
                                              category = EXCLUDED.category, subcategory = EXCLUDED.subcategory,
                                              ingested_at = now()""",
            p,
        )


def log_query(question: str, answer: str, sources: list[dict], model: str) -> int:
    with connect() as conn:
        return conn.execute(
            "INSERT INTO queries (question, answer, sources, model) VALUES (%s, %s, %s, %s) RETURNING id",
            (question, answer, Jsonb(sources), model),
        ).fetchone()["id"]


def list_papers() -> list[dict]:
    with connect() as conn:
        return conn.execute("SELECT * FROM papers ORDER BY category, subcategory, ingested_at DESC").fetchall()


def get_paper(paper_id: str) -> dict | None:
    with connect() as conn:
        return conn.execute("SELECT * FROM papers WHERE id = %s", (paper_id,)).fetchone()


def list_categories() -> list[dict]:
    with connect() as conn:
        return conn.execute(
            """SELECT DISTINCT category, subcategory FROM papers
               WHERE category IS NOT NULL ORDER BY category, subcategory"""
        ).fetchall()


def list_queries(limit: int) -> list[dict]:
    with connect() as conn:
        return conn.execute("SELECT * FROM queries ORDER BY id DESC LIMIT %s", (limit,)).fetchall()


def save_note(body: str, paper_id: str | None, query_id: int | None) -> dict:
    with connect() as conn:
        return conn.execute(
            "INSERT INTO notes (body, paper_id, query_id) VALUES (%s, %s, %s) RETURNING *",
            (body, paper_id, query_id),
        ).fetchone()


def list_notes(paper_id: str | None = None) -> list[dict]:
    with connect() as conn:
        return conn.execute(
            """SELECT n.*, p.filename, p.title, q.question
               FROM notes n
               LEFT JOIN papers p ON p.id = n.paper_id
               LEFT JOIN queries q ON q.id = n.query_id
               WHERE %(pid)s::text IS NULL OR n.paper_id = %(pid)s
               ORDER BY n.id""",
            {"pid": paper_id},
        ).fetchall()


def get_setting(name: str) -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE name = %s", (name,)).fetchone()
        return row and row["value"]


def set_setting(name: str, value: str | None):
    with connect() as conn:
        if value is None:
            conn.execute("DELETE FROM settings WHERE name = %s", (name,))
        else:
            conn.execute(
                "INSERT INTO settings (name, value) VALUES (%s, %s) ON CONFLICT (name) DO UPDATE SET value = EXCLUDED.value",
                (name, value),
            )
