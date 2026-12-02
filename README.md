# Paper Analyser

Local RAG over optimization / ML papers: **Ollama** (embeddings + LLM) · **LangChain** (orchestration) · **PyMuPDF** (parsing) · **Chroma** (vector store) · **PostgreSQL** (paper records, Q&A history) · **FastAPI**.

## Run

```bash
docker compose up --build        # first start pulls the models (several GB)
```

Open the UI at **http://localhost:8501**: upload/index papers, ask questions, write notes and export them as Markdown. Everything below is also available through the API.

## Use

```bash
# index PDFs dropped into ./papers
curl -X POST localhost:8001/ingest/folder

# or upload one
curl -F file=@adam.pdf localhost:8001/ingest

# ask
curl -X POST localhost:8001/ask -H 'content-type: application/json' \
  -d '{"question": "How does AdamW decouple weight decay from the gradient update?"}'

# save a note (paper_id and query_id are optional; get them from /papers and /ask)
curl -X POST localhost:8001/notes -H 'content-type: application/json' \
  -d '{"body": "Decoupled decay matters most with long schedules.", "paper_id": "<id>"}'

# export notes as Markdown (all, or ?paper_id=<id>)
curl -OJ localhost:8001/notes/export
```

List indexed papers: `GET /papers` · past questions: `GET /queries?limit=20`

API docs: http://localhost:8001/docs

Change models with env vars, e.g. `LLM_MODEL=qwen2.5:14b docker compose up`.

### Retrieval

Each chunk is prefixed, at ingest, with one or two sentences written by the local LLM that situate it in the paper
(Anthropic's *Contextual Retrieval*): a chunk of bare formulas still matches "bias correction". Search is vector
similarity with `bge-m3` (multilingual, so French questions find English papers): the 40 nearest chunks are then
re-ranked by a cross-encoder (`RERANK_MODEL`, default `BAAI/bge-reranker-v2-m3`, ~0.7 s on the GPU; `RERANK_MODEL=`
disables it, which CPU-only machines should do: ~35 s per question there). The contexts cost ~4 s per chunk on a laptop GPU (a few minutes
per paper) the first time only: they are cached in Chroma.

### Figures

At ingest, every page with a figure caption ("Figure N" / "Fig. N") or an embedded image is rendered and described
by a local vision model (`VISION_MODEL`, default `qwen2.5vl:3b`). The descriptions are indexed as extra chunks,
so questions about plots and diagrams can retrieve them; the UI shows the page image next to such sources
(`GET /figures/{paper_id}/{page}`). Descriptions are cached in Chroma, so re-indexing doesn't redo them.
`VISION_MODEL= docker compose up` turns it off.

### Claude (optional)

Paste an Anthropic API key (platform.claude.com → API keys) in the **Claude** panel of the sidebar. It is checked
with Anthropic, stored in Postgres (`settings` table) and never returned by the API. `ANTHROPIC_API_KEY` in the
environment still works; a key pasted in the UI takes precedence. With a key:

- the Ask tab offers **Claude** next to the local model (or `"provider": "claude"` in `POST /ask`);
- new papers can be **classified by Claude** (better categories than the local 8B).

Only questions with their retrieved excerpts, and the first page of each paper for classification, are sent to
Anthropic; embeddings and figure descriptions stay local. Model: `CLAUDE_MODEL` (default `claude-opus-5-5`).

### Groq (optional, free tier)

Same as Claude, in the **Groq** panel (key from console.groq.com → API Keys, or `GROQ_API_KEY`). Groq runs larger
open models than the local one; model: `GROQ_MODEL` (default `openai/gpt-oss-120b`; Groq retires models, so check
its list if you get "model does not exist"). The free tier is rate-limited: a 429 error means the quota is used up.

**Classify new papers with** (sidebar) picks local, Groq or Claude; if the chosen one is not configured or fails,
the local model classifies the paper.

## Test

```bash
docker compose up -d postgres
docker compose run --rm --no-deps app pytest -q
docker compose run --rm --no-deps ui pytest -q
```

Retrieval quality, on the indexed papers (27 questions with known answer passages, in `app/eval_retrieval.py`):

```bash
docker compose exec app python eval_retrieval.py          # rank of the answer passage per question, top-k hit rate, MRR
docker compose exec app python eval_retrieval.py --check  # sanity check: chunks matching each expected answer
```

## Layout

- `app/rag.py` – PDF parsing, chunking, Chroma store, LangChain QA chain
- `app/db.py` – Postgres tables: `papers`, `queries`, `notes`
- `app/main.py` – HTTP API
- `ui/app.py` – Streamlit UI (calls the API)
- `papers/` – your PDFs (mounted into the container)
