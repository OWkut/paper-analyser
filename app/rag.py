"""Parse PDFs (PyMuPDF), store chunks in Chroma, answer with a LangChain chain over Ollama."""
import hashlib
import json
import base64
import os
import re
from collections import Counter
from functools import cache
from pathlib import Path

import anthropic
import httpx
import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import db

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")  # multilingual: French questions find English papers
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen2.5vl:3b")  # empty string disables figure indexing
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)

SYSTEM_PROMPT = """You are a research assistant specialised in optimization and machine learning papers
(optimizers, convergence analysis, training efficiency, architectures, benchmarks).
Answer ONLY from the provided excerpts. Cite sources as [file p.N].
If the excerpts do not contain the answer, say so. Keep math in LaTeX."""

HUMAN_PROMPT = "Excerpts:\n{context}\n\nQuestion: {question}"

CHAIN = (
    ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])
    | ChatOllama(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=0)  # default 0.8 invents facts not in the excerpts
    | StrOutputParser()
)

# Fixed top level so the LLM can't fork "Optimization" / "Optimizers"; subcategories stay free.
# The definitions matter: without them an 8B model files ResNet under Optimization.
CATEGORIES = {
    "Optimization": "optimizers, learning-rate schedules, training algorithms",
    "Reinforcement Learning": "agents, policies, value functions",
    "Architectures": "new network designs or layers",
    "Scaling & Efficiency": "scaling laws, compute/data budgets, efficient training or inference",
    "Generalization & Theory": "regularization, generalization, convergence theory",
    "Generative Models": "diffusion, GANs, VAEs, language modelling objectives",
    "Other": "anything else",
}

CLASSIFY_PROMPT = """Classify this machine learning paper by its MAIN contribution.

category, exactly one of:
{categories}

subcategory: 1-3 words naming the specific topic of THIS paper (e.g. its method family).
Existing subcategories are listed only to keep spelling consistent: reuse one ONLY if this paper is about
exactly that topic, otherwise invent a new one:
{existing}

Paper start:
{text}"""

CATEGORY_LIST = "\n".join(f"- {name}: {desc}" for name, desc in CATEGORIES.items())

CLASSIFY_SCHEMA = {  # enforced while decoding, by Ollama and by Claude's structured outputs
    "type": "object",
    "properties": {"category": {"type": "string", "enum": list(CATEGORIES)}, "subcategory": {"type": "string"}},
    "required": ["category", "subcategory"],
    "additionalProperties": False,
}

CLASSIFIER = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=0, format=CLASSIFY_SCHEMA)


def parse_category(raw: str, existing: list[dict]) -> dict:
    """LLM JSON -> {category, subcategory}. Category must be in CATEGORIES; subcategory reuses existing spelling."""
    try:
        d = json.loads(raw)
        cat = str(d["category"]).strip()
        sub = str(d.get("subcategory") or "").strip()[:80] or None
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"category": "Other", "subcategory": None}
    cat = next((c for c in CATEGORIES if c.lower() == cat.lower()), "Other")
    for e in existing:
        if e["category"] == cat and sub and e["subcategory"] and e["subcategory"].lower() == sub.lower():
            sub = e["subcategory"]
    return {"category": cat, "subcategory": sub}


def classify(docs: list[Document]) -> dict:
    existing = db.list_categories()
    listing = "\n".join(f"- {e['category']} / {e['subcategory'] or '-'}" for e in existing) or "(none yet)"
    text = "\n".join(d.page_content for d in docs[:4])[:4000]  # title + abstract + intro
    prompt = CLASSIFY_PROMPT.format(categories=CATEGORY_LIST, existing=listing, text=text)
    provider = db.get_setting("classify_provider") or "claude"  # chosen in the UI; unavailable -> local
    raw = (classify_claude(prompt) if provider == "claude" and claude_key()
           else classify_groq(prompt) if provider == "groq" and groq_key() else None)
    return parse_category(raw or CLASSIFIER.invoke(prompt).content, existing)


def classify_groq(prompt: str) -> str | None:
    """JSON mode only guarantees valid JSON, not the schema: parse_category() falls back to "Other" on bad keys."""
    try:
        return groq_chat([{"role": "system", "content": 'Reply with JSON: {"category": "...", "subcategory": "..."}'},
                          {"role": "user", "content": prompt}], response_format={"type": "json_object"})
    except httpx.HTTPError as e:
        print(f"Groq classification failed, using local model: {e}")
        return None


def classify_claude(prompt: str) -> str | None:
    """Claude classifies far better than the local 8B model; any failure falls back to local so ingest never breaks."""
    try:
        response = claude().beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": CLASSIFY_SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIError as e:
        print(f"Claude classification failed, using local model: {e}")
        return None
    if response.stop_reason == "refusal":
        return None
    return next((b.text for b in response.content if b.type == "text"), None)


# Expand ligatures ("ﬁrst" -> "first") and join words split across lines ("en-\ntropy" -> "entropy"): both break
# embeddings. Side effect: a real hyphen at a line end is dropped too ("off-\npolicy" -> "offpolicy").
TEXT_FLAGS = (pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES) | pymupdf.TEXT_DEHYPHENATE


# TeX's math-extension font (cmex) puts big delimiters at codes 0x00-0x1F, which PyMuPDF returns as control chars:
# "\x00a\x01" is "(a)". NUL also makes Postgres reject the sources JSON when a question is logged.
# shortcut: assumes the standard cmex10 layout; another font using these codes would get wrong delimiters.
TEX_DELIMITERS = {i: c for i, c in enumerate("()[]⌊⌋⌈⌉{}⟨⟩|‖/\\()()[]⌊⌋⌈⌉{}⟨⟩/\\") if chr(i) not in "\t\n"}


def page_text(page) -> str:
    return page.get_text(flags=TEXT_FLAGS).translate(TEX_DELIMITERS)


FIGURE_CAPTION = re.compile(r"^\s*(Figure|Fig\.)\s*\d+", re.MULTILINE)

# Small VLMs grab an easy "NONE" exit on dense plot pages, so say up front that a figure is there.
FIGURE_PROMPT = """This page from a research paper contains at least one figure (plot, chart or diagram); its caption
starts with "Figure N". Describe every figure so that someone who cannot see it can answer questions about it:
start with its number (e.g. "Figure 2"), then what it shows, axes and units, compared methods, trends and the main
takeaway. Ignore body text and tables. Reply NONE only if there is truly no figure on the page."""


def render_page(path: Path, page_no: int, dpi: int = 150) -> bytes:
    with pymupdf.open(path) as pdf:
        return pdf[page_no - 1].get_pixmap(dpi=dpi).tobytes("png")


def figure_pages(path: Path) -> list[int]:
    """Pages with a figure caption, or an embedded image (most plots are vector, so captions matter most)."""
    with pymupdf.open(path) as pdf:
        return [n for n, page in enumerate(pdf, start=1) if FIGURE_CAPTION.search(page_text(page)) or page.get_images()]


def describe_page(png: bytes) -> str | None:
    # shortcut: whole-page render, so small figures lose detail; crop to figure regions if descriptions are vague.
    msg = HumanMessage(content=[
        {"type": "text", "text": FIGURE_PROMPT},
        {"type": "image_url", "image_url": "data:image/png;base64," + base64.b64encode(png).decode()},
    ])
    text = ChatOllama(model=VISION_MODEL, base_url=OLLAMA_HOST, temperature=0).invoke([msg]).content.strip()
    return None if not text or text.upper().startswith("NONE") else text


def strip_context(text: str, meta: dict | None) -> str:
    """Stored chunk text minus the context prefix that contextualize() added."""
    ctx = (meta or {}).get("context")
    return text[len(ctx) + 2:] if ctx and text.startswith(ctx) else text


def load_figures(path: Path, paper_id: str) -> tuple[list[str], list[Document]]:
    """One "figure" chunk per page with figures. Descriptions already in Chroma are reused: the VLM is slow."""
    pages = figure_pages(path) if VISION_MODEL else []
    ids = [f"{paper_id}-{n}-fig" for n in pages]
    got = store().get(ids=ids) if ids else {"ids": [], "documents": [], "metadatas": []}
    known = {i: strip_context(t, m) for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])}
    out_ids, docs = [], []
    for n, fid in zip(pages, ids):
        text = known.get(fid) or describe_page(render_page(path, n))
        if text:
            out_ids.append(fid)
            docs.append(Document(text, metadata={"paper_id": paper_id, "source": path.name, "page": n, "kind": "figure"}))
    return out_ids, docs


def claude_key() -> str | None:
    """Key pasted in the UI wins over the ANTHROPIC_API_KEY env var."""
    return db.get_setting("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY") or None


@cache
def _client(key: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=key)


def claude() -> anthropic.Anthropic:
    return _client(claude_key())


def check_key(key: str):
    """Raises anthropic.AuthenticationError for a bad key. Listing models costs no tokens."""
    anthropic.Anthropic(api_key=key).models.list(limit=1)


def ask_claude(context: str, question: str) -> str:
    response = claude().beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": HUMAN_PROMPT.format(context=context, question=question)}],
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # on a safety decline, the API retries on a fallback model in the same call
    )
    if response.stop_reason == "refusal":
        return "Claude declined to answer this question."
    return "".join(b.text for b in response.content if b.type == "text")


GROQ_API = "https://api.groq.com/openai/v1"


def groq_key() -> str | None:
    """Key pasted in the UI wins over the GROQ_API_KEY env var."""
    return db.get_setting("groq_api_key") or os.getenv("GROQ_API_KEY") or None


def check_groq_key(key: str):
    """Raises httpx.HTTPStatusError (401) for a bad key. Listing models costs no tokens."""
    httpx.get(f"{GROQ_API}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30).raise_for_status()


def groq_chat(messages: list[dict], **extra) -> str:
    """Groq's OpenAI-compatible API. Raises httpx.HTTPStatusError (e.g. 429 when the free quota runs out)."""
    r = httpx.post(f"{GROQ_API}/chat/completions", headers={"Authorization": f"Bearer {groq_key()}"},
                   json={"model": GROQ_MODEL, "temperature": 0, "messages": messages, **extra}, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_groq(context: str, question: str) -> str:
    return groq_chat([{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": HUMAN_PROMPT.format(context=context, question=question)}])


@cache
def store() -> Chroma:
    return Chroma(
        # one collection per embedding model: vectors from different models can't share an index
        collection_name="papers-" + re.sub(r"[^a-zA-Z0-9]+", "-", EMBED_MODEL).strip("-"),
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST),
        persist_directory=os.getenv("CHROMA_PATH", "./chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_pdf(path: Path) -> tuple[dict, list[str], list[Document]]:
    """Return the paper record (for Postgres) and its page-tagged chunks (for Chroma).
    Ids are content-hashed, so re-ingesting the same PDF overwrites instead of duplicating."""
    data = path.read_bytes()
    paper_id = hashlib.sha256(data).hexdigest()[:16]
    ids, docs = [], []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        meta, pages = pdf.metadata or {}, pdf.page_count
        for page_no, page in enumerate(pdf, start=1):
            for i, piece in enumerate(SPLITTER.split_text(page_text(page))):
                ids.append(f"{paper_id}-{page_no}-{i}")
                docs.append(Document(piece, metadata={"paper_id": paper_id, "source": path.name, "page": page_no}))
    paper = {
        "id": paper_id, "filename": path.name, "pages": pages, "chunks": len(docs),
        "title": meta.get("title") or None, "authors": meta.get("author") or None,
    }
    return paper, ids, docs


# --- Contextual retrieval (Anthropic, 2024): each chunk gets 1-2 LLM-written sentences situating it in the paper,
# embedded with it, so a chunk of bare formulas still matches "bias correction".
CONTEXT_PROMPT = """<paper_start>
{head}
</paper_start>
<page number="{page}">
{page_text}
</page>
Here is a chunk from that page:
<chunk>
{chunk}
</chunk>
Write one or two short sentences situating this chunk within the paper (paper name, section, what it explains)
to improve search retrieval. Answer only with those sentences."""

CONTEXTUALIZER = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=0)


def contextualize(path: Path, ids: list[str], docs: list[Document]):
    """Prefix each chunk with its context, in place. Contexts already in Chroma are reused: ~2-3 s per chunk on GPU."""
    got, new = store().get(ids=ids), dict(zip(ids, docs))
    known = {i: m.get("context") for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])
             if strip_context(t, m) == new[i].page_content}  # chunk text changed -> write a new context
    with pymupdf.open(path) as pdf:
        pages = [page_text(page) for page in pdf]
    head = pages[0][:1500]  # title + abstract; the whole paper won't fit the local model's 4k context
    for i, d in zip(ids, docs):
        # stable head+page first, chunk last: Ollama reuses the cached prompt prefix across a page's chunks
        ctx = known.get(i) or CONTEXTUALIZER.invoke(CONTEXT_PROMPT.format(
            head=head, page=d.metadata["page"], page_text=pages[d.metadata["page"] - 1][:6000], chunk=d.page_content,
        )).content.strip()
        d.metadata["context"] = ctx
        d.page_content = f"{ctx}\n\n{d.page_content}"


def ingest_pdf(path: Path) -> dict:
    paper, ids, docs = load_pdf(path)
    paper |= classify(docs) if docs else {"category": "Other", "subcategory": None}
    if docs:
        contextualize(path, ids, docs)
    fig_ids, fig_docs = load_figures(path, paper["id"])
    if fig_docs:  # without it "Figure 1" doesn't say which paper it belongs to
        contextualize(path, fig_ids, fig_docs)
    ids, docs = ids + fig_ids, docs + fig_docs
    paper["figures"] = len(fig_docs)
    for d in docs:  # Chroma metadata can't hold None
        d.metadata |= {"category": paper["category"], "subcategory": paper["subcategory"] or ""}
    stale = set(store().get(where={"paper_id": paper["id"]}, include=[])["ids"]) - set(ids)
    if stale:  # e.g. text extraction changed: a page now splits into fewer chunks
        store().delete(ids=list(stale))
    if docs:
        store().add_documents(docs, ids=ids)
    db.save_paper(paper)
    return paper


FIGURE_REF = re.compile(r"\bfig(?:ure)?\.?\s*(\d+)", re.IGNORECASE)


# Cross-encoder reranker: reads question and chunk together, so it ranks far more finely than vector similarity.
# On our eval it lifted answers found at rank ~30 into the top 3, hence the wide candidate pool.
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")  # multilingual; empty string disables
RERANK_CANDIDATES = 40


@cache
def reranker():
    import torch  # heavy: only loaded when reranking is on
    from sentence_transformers import CrossEncoder
    gpu = torch.cuda.is_available()  # CPU works but takes ~35 s per question for 40 candidates
    return CrossEncoder(RERANK_MODEL, max_length=512, device="cuda" if gpu else "cpu",
                        model_kwargs={"torch_dtype": torch.float16} if gpu else {})


def rerank(question: str, docs: list[Document], k: int) -> list[Document]:
    import torch
    try:
        scores = reranker().predict([(question, d.page_content) for d in docs], batch_size=16)
    except torch.OutOfMemoryError:
        # 6 GB is shared with Ollama: if its models hold the VRAM, answer with vector order rather than fail
        print("Reranker out of GPU memory, using vector order for this question")
        torch.cuda.empty_cache()
        return docs[:k]
    return [d for _, d in sorted(zip(scores, docs), key=lambda pair: -pair[0])][:k]


def retrieve(question: str, k: int = 6, category: str | None = None) -> list[Document]:
    # BM25 + rank fusion was tried and removed: no gain over contextual chunks alone on our eval (eval_retrieval.py).
    where = {"category": category} if category else None
    if RERANK_MODEL:
        docs = rerank(question, store().similarity_search(question, k=max(RERANK_CANDIDATES, k), filter=where), k)
    else:
        docs = store().similarity_search(question, k=k, filter=where)
    # "What does Figure 1 of ResNet show?" says nothing about the figure's content, so similarity misses it.
    # Fetch the descriptions holding that figure number, and prefer the paper the normal results point to
    # (they're about ResNet even when the figure isn't: an acronym rarely appears in the paper's own title).
    # The figure goes first, after reranking: the reranker can't tell "Figure 1" from "Figure 4" either.
    refs = set(FIGURE_REF.findall(question))
    if not refs:
        return docs
    fig_where = {"$and": [{"kind": "figure"}, where]} if where else {"kind": "figure"}
    has_ref = [{"$contains": f"{word} {n}"} for n in refs for word in ("Figure", "Fig.")]
    figs = [d for d in store().similarity_search(question, k=10, filter=fig_where, where_document={"$or": has_ref})
            if any(re.search(rf"\bFig(?:ure)?\.?\s*{n}\b", strip_context(d.page_content, d.metadata)) for n in refs)]
    if docs and figs:
        paper = Counter(d.metadata["paper_id"] for d in docs).most_common(1)[0][0]
        figs = [d for d in figs if d.metadata["paper_id"] == paper] or figs
    figs = figs[:len(refs)]
    seen = {d.id for d in figs}
    return (figs + [d for d in docs if d.id not in seen])[:k]


def ask(question: str, k: int = 6, category: str | None = None, provider: str = "local") -> dict:
    docs = retrieve(question, k, category)
    if not docs:
        return {"answer": "No papers indexed yet.", "sources": []}
    context = "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page']}]{' (figure description)' * (d.metadata.get('kind') == 'figure')}\n"
        f"{d.page_content}" for d in docs)
    if provider == "claude":
        answer, model = ask_claude(context, question), CLAUDE_MODEL
    elif provider == "groq":
        answer, model = ask_groq(context, question), GROQ_MODEL
    else:
        answer, model = CHAIN.invoke({"context": context, "question": question}), LLM_MODEL
    # "text": the exact passage the model read, minus the generated context, so the reader can check the answer
    sources = [{**{key: v for key, v in d.metadata.items() if key != "context"},
                "text": strip_context(d.page_content, d.metadata)} for d in docs]
    query_id = db.log_query(question, answer, sources, model)
    return {"query_id": query_id, "answer": answer, "sources": sources, "model": model}
