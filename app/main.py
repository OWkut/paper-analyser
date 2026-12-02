import os
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response
from typing import Literal

from pydantic import BaseModel, Field

import db
import rag

PAPERS_DIR = Path(os.getenv("PAPERS_DIR", "./papers"))


@asynccontextmanager
async def lifespan(_app):
    db.init()
    yield


app = FastAPI(title="Paper Analyser", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(6, ge=1, le=30)
    category: str | None = None  # restrict retrieval to one category (see GET /categories)
    provider: Literal["local", "claude", "groq"] = "local"  # see GET /providers


class Note(BaseModel):
    body: str = Field(min_length=1)
    paper_id: str | None = None  # from GET /papers
    query_id: int | None = None  # from POST /ask or GET /queries


def notes_markdown(notes: list[dict]) -> str:
    out = ["# Paper notes", ""]
    for n in notes:
        out.append(f"## Note {n['id']} · {n['created_at']:%Y-%m-%d %H:%M}")
        if n["paper_id"]:
            out.append(f"*Paper:* {n['title'] or n['filename']}  ")
        if n["query_id"]:
            out.append(f"*Question:* {n['question']}  ")
        out += ["", n["body"], ""]
    return "\n".join(out)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile):
    name = Path(file.filename or "").name  # strip any path parts the client sent
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    dest = PAPERS_DIR / name
    dest.write_bytes(await file.read())
    return rag.ingest_pdf(dest)


@app.post("/ingest/folder")
def ingest_folder():
    """Index every PDF already sitting in ./papers."""
    return [rag.ingest_pdf(p) for p in sorted(PAPERS_DIR.glob("*.pdf"))]


@app.post("/ask")
def ask(q: Question):
    if q.provider == "claude" and not rag.claude_key():
        raise HTTPException(400, "Claude is not configured: add an API key in the UI or set ANTHROPIC_API_KEY")
    if q.provider == "groq" and not rag.groq_key():
        raise HTTPException(400, "Groq is not configured: add an API key in the UI or set GROQ_API_KEY")
    try:
        return rag.ask(q.question, q.k, q.category, q.provider)
    except anthropic.APIStatusError as e:  # e.g. no credits, invalid model: show Anthropic's own message
        err = e.body.get("error", {}) if isinstance(e.body, dict) else {}
        raise HTTPException(502, f"Claude: {err.get('message') or e.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Claude: could not reach Anthropic")
    except httpx.HTTPStatusError as e:  # e.g. 429 rate limit, unknown model: show Groq's own message
        try:
            msg = e.response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = e.response.text
        raise HTTPException(502, f"Groq: {msg}")
    except httpx.RequestError:
        raise HTTPException(502, "Groq: could not reach Groq")


@app.get("/providers")
def providers():
    key_source = "ui" if db.get_setting("anthropic_api_key") else "env" if os.getenv("ANTHROPIC_API_KEY") else None
    groq_source = "ui" if db.get_setting("groq_api_key") else "env" if os.getenv("GROQ_API_KEY") else None
    return {"local": rag.LLM_MODEL, "claude": rag.CLAUDE_MODEL if key_source else None, "claude_key": key_source,
            "groq": rag.GROQ_MODEL if groq_source else None, "groq_key": groq_source,
            "classify": db.get_setting("classify_provider") or "claude"}


class Provider(BaseModel):
    provider: Literal["local", "claude", "groq"]


@app.put("/settings/classify-provider", status_code=204)
def set_classify_provider(body: Provider):
    """Model that classifies new papers; if it is not configured or fails, the local model does it."""
    db.set_setting("classify_provider", body.provider)


class ApiKey(BaseModel):
    key: str = Field(min_length=10, max_length=500)


@app.put("/settings/anthropic-key", status_code=204)
def set_anthropic_key(body: ApiKey):
    """Checked against Anthropic before saving; never returned by any endpoint."""
    key = body.key.strip()
    try:
        rag.check_key(key)
    except anthropic.AuthenticationError:
        raise HTTPException(400, "Anthropic rejected this API key")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Could not reach Anthropic to check the key")
    db.set_setting("anthropic_api_key", key)


@app.delete("/settings/anthropic-key", status_code=204)
def delete_anthropic_key():
    db.set_setting("anthropic_api_key", None)


@app.put("/settings/groq-key", status_code=204)
def set_groq_key(body: ApiKey):
    """Checked against Groq before saving; never returned by any endpoint."""
    key = body.key.strip()
    try:
        rag.check_groq_key(key)
    except httpx.HTTPStatusError as e:
        raise HTTPException(400 if e.response.status_code in (401, 403) else 502,
                            "Groq rejected this API key" if e.response.status_code in (401, 403)
                            else f"Groq error {e.response.status_code} while checking the key")
    except httpx.RequestError:
        raise HTTPException(502, "Could not reach Groq to check the key")
    db.set_setting("groq_api_key", key)


@app.delete("/settings/groq-key", status_code=204)
def delete_groq_key():
    db.set_setting("groq_api_key", None)


@app.get("/papers")
def papers():
    return db.list_papers()


@app.get("/figures/{paper_id}/{page}")
def figure(paper_id: str, page: int):
    """PNG of the page a figure description came from, rendered from the stored PDF."""
    paper = db.get_paper(paper_id)
    if not paper or not 1 <= page <= paper["pages"] or not (PAPERS_DIR / paper["filename"]).exists():
        raise HTTPException(404, "Unknown paper or page")
    return Response(rag.render_page(PAPERS_DIR / paper["filename"], page), media_type="image/png")


@app.get("/categories")
def categories():
    return db.list_categories()


@app.get("/queries")
def queries(limit: int = Query(50, ge=1, le=500)):
    return db.list_queries(limit)


@app.post("/notes", status_code=201)
def add_note(note: Note):
    try:
        return db.save_note(note.body, note.paper_id, note.query_id)
    except psycopg.errors.ForeignKeyViolation:
        raise HTTPException(404, "Unknown paper_id or query_id")


@app.get("/notes")
def notes(paper_id: str | None = None):
    return db.list_notes(paper_id)


@app.get("/notes/export")
def export_notes(paper_id: str | None = None):
    return PlainTextResponse(
        notes_markdown(db.list_notes(paper_id)),
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="notes.md"'},
    )
