import os

import psycopg
import pymupdf
import pytest
from langchain_core.documents import Document

import db


@pytest.fixture(autouse=True)
def no_reranker(monkeypatch):
    """Tests never download or run the real reranker; test_rerank_* turn a fake one on."""
    import rag
    monkeypatch.setattr(rag, "RERANK_MODEL", "")
from main import notes_markdown
from rag import load_pdf, parse_category


def make_pdf(path, pages, title=""):
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((40, 40), text, fontsize=6)
        pdf.set_metadata({"title": title})
        pdf.save(path)


def test_load_pdf(tmp_path):
    long_page = "\n".join(f"line {i}: stochastic gradient descent with momentum" for i in range(60))
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, ["Adam: a method for stochastic optimization", "", long_page], title="Adam")

    paper, ids, docs = load_pdf(pdf)

    assert paper["title"] == "Adam" and paper["pages"] == 3 and paper["chunks"] == len(docs)
    assert len(ids) == len(docs) == len(set(ids))
    assert all(i.startswith(paper["id"]) for i in ids)
    assert docs[0].page_content.startswith("Adam")
    assert docs[0].metadata == {"paper_id": paper["id"], "source": "paper.pdf", "page": 1}
    assert {d.metadata["page"] for d in docs} == {1, 3}  # empty page 2 skipped
    assert sum(d.metadata["page"] == 3 for d in docs) > 1  # long page was split
    assert load_pdf(pdf)[1] == ids  # deterministic ids -> re-ingest upserts


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs Postgres")
def test_db_roundtrip():
    db.init()
    paper = {"id": "test-0000", "filename": "t.pdf", "title": None, "authors": None, "pages": 1, "chunks": 2,
             "category": "Test Cat", "subcategory": None}
    try:
        db.save_paper(paper)
        db.save_paper({**paper, "chunks": 3})  # re-ingest updates, no duplicate
        rows = [p for p in db.list_papers() if p["id"] == "test-0000"]
        assert len(rows) == 1 and rows[0]["chunks"] == 3
        assert {"category": "Test Cat", "subcategory": None} in db.list_categories()

        qid = db.log_query("test-q?", "a", [{"source": "t.pdf", "page": 1}], "m")
        assert db.list_queries(1)[0]["sources"] == [{"source": "t.pdf", "page": 1}]

        note = db.save_note("test-note", "test-0000", qid)
        [row] = [n for n in db.list_notes("test-0000") if n["id"] == note["id"]]
        assert row["filename"] == "t.pdf" and row["question"] == "test-q?"
        assert "*Question:* test-q?" in notes_markdown([row])
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            db.save_note("x", "no-such-paper", None)
    finally:
        with db.connect() as conn:
            conn.execute("DELETE FROM notes WHERE body = 'test-note'")
            conn.execute("DELETE FROM papers WHERE id = 'test-0000'")
            conn.execute("DELETE FROM queries WHERE question = 'test-q?'")


def test_notes_markdown():
    from datetime import datetime
    md = notes_markdown([
        {"id": 1, "created_at": datetime(2026, 12, 1, 9, 30), "body": "Warmup matters.",
         "paper_id": "abc", "title": None, "filename": "adam.pdf", "query_id": None, "question": None},
    ])
    assert "## Note 1 · 2026-12-01 09:30" in md
    assert "*Paper:* adam.pdf" in md and "Warmup matters." in md and "Question" not in md


def test_parse_category():
    existing = [{"category": "Reinforcement Learning", "subcategory": "Policy Gradient"}]
    assert parse_category('{"category": "reinforcement learning", "subcategory": "policy gradient"}', existing) == \
        {"category": "Reinforcement Learning", "subcategory": "Policy Gradient"}  # reuses existing spelling
    assert parse_category('{"category": "Optimization", "subcategory": ""}', existing) == \
        {"category": "Optimization", "subcategory": None}
    assert parse_category('{"category": "Optimizers", "subcategory": "Adam"}', existing)["category"] == "Other"  # not in list
    for bad in ("not json", "[]", '{"sub": "x"}', '{"category": ""}'):
        assert parse_category(bad, existing)["category"] == "Other"


def test_ask_claude(monkeypatch):
    from types import SimpleNamespace as NS
    import rag
    sent = {}

    def create(**kw):
        sent.update(kw)
        return NS(stop_reason=reply["stop"], content=[NS(type="thinking"), NS(type="text", text="Clip the ratio [PPO.pdf p.3].")])

    monkeypatch.setattr(rag, "claude", lambda: NS(beta=NS(messages=NS(create=create))))
    reply = {"stop": "end_turn"}
    assert rag.ask_claude("ctx", "q?") == "Clip the ratio [PPO.pdf p.3]."  # thinking blocks skipped
    assert sent["system"] == rag.SYSTEM_PROMPT and "ctx" in sent["messages"][0]["content"]
    reply["stop"] = "refusal"
    assert "declined" in rag.ask_claude("ctx", "q?")


def test_ask_rejects_claude_without_key(monkeypatch):
    from fastapi.testclient import TestClient
    import main, rag
    monkeypatch.setattr(rag, "claude_key", lambda: None)
    monkeypatch.setattr(main.db, "get_setting", lambda name: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = TestClient(main.app).post("/ask", json={"question": "q", "provider": "claude"})
    assert r.status_code == 400 and "API key" in r.text
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert TestClient(main.app).get("/providers").json() == {"local": rag.LLM_MODEL, "claude": None, "claude_key": None,
                                                             "groq": None, "groq_key": None, "classify": "claude"}
    r = TestClient(main.app).post("/ask", json={"question": "q", "provider": "groq"})
    assert r.status_code == 400 and "GROQ_API_KEY" in r.text


def test_ask_groq(monkeypatch):
    import httpx
    from fastapi.testclient import TestClient
    import main, rag
    monkeypatch.setattr(rag, "groq_key", lambda: "gsk-test")
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(json, auth=headers["Authorization"])
        status = 429 if "quota" in json["messages"][1]["content"] else 200
        body = {"error": {"message": "Rate limit reached"}} if status == 429 else {
            "choices": [{"message": {"content": "Bias from zero init [adam.pdf p.3]."}}]}
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))
    monkeypatch.setattr(rag.httpx, "post", fake_post)
    assert rag.ask_groq("ctx", "q?") == "Bias from zero init [adam.pdf p.3]."
    assert sent["auth"] == "Bearer gsk-test" and sent["messages"][0]["content"] == rag.SYSTEM_PROMPT
    monkeypatch.setattr(rag, "ask", lambda *a: rag.ask_groq("quota", "q"))
    r = TestClient(main.app).post("/ask", json={"question": "q", "provider": "groq"})
    assert r.status_code == 502 and "Rate limit reached" in r.text


def test_set_anthropic_key(monkeypatch):
    import httpx2
    from fastapi.testclient import TestClient
    import anthropic, main, rag
    saved = {}
    monkeypatch.setattr(main.db, "set_setting", lambda name, value: saved.__setitem__(name, value))
    monkeypatch.setattr(main.db, "get_setting", lambda name: saved.get(name))

    def check(key):
        if key != "sk-ant-good-key":
            req = httpx2.Request("GET", "https://api.anthropic.com/v1/models")
            raise anthropic.AuthenticationError("bad", response=httpx2.Response(401, request=req), body=None)
    monkeypatch.setattr(rag, "check_key", check)
    c = TestClient(main.app)

    assert c.put("/settings/anthropic-key", json={"key": "sk-ant-bad-key"}).status_code == 400
    assert saved == {}  # rejected key is not stored
    assert c.put("/settings/anthropic-key", json={"key": " sk-ant-good-key "}).status_code == 204
    assert saved == {"anthropic_api_key": "sk-ant-good-key"}
    p = c.get("/providers").json()
    assert p["claude_key"] == "ui" and "sk-ant" not in str(p)  # key never echoed
    assert c.delete("/settings/anthropic-key").status_code == 204 and saved["anthropic_api_key"] is None


def test_tex_delimiters():
    from rag import TEX_DELIMITERS
    assert len(TEX_DELIMITERS) == 30  # 0x00-0x1F minus tab and newline
    assert "log \x00Nopt\n\x01 and \x14x\x15\n".translate(TEX_DELIMITERS) == "log (Nopt\n) and [x]\n"


def test_set_groq_key(monkeypatch):
    import httpx
    from fastapi.testclient import TestClient
    import main, rag
    saved = {}
    monkeypatch.setattr(main.db, "set_setting", lambda name, value: saved.__setitem__(name, value))
    monkeypatch.setattr(main.db, "get_setting", lambda name: saved.get(name))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def fake_get(url, headers, timeout):
        status = 200 if headers["Authorization"] == "Bearer gsk-good-key" else 401
        return httpx.Response(status, json={}, request=httpx.Request("GET", url))
    monkeypatch.setattr(rag.httpx, "get", fake_get)
    c = TestClient(main.app)

    assert c.put("/settings/groq-key", json={"key": "gsk-bad-key"}).status_code == 400 and saved == {}
    assert c.put("/settings/groq-key", json={"key": " gsk-good-key "}).status_code == 204
    p = c.get("/providers").json()
    assert p["groq_key"] == "ui" and p["groq"] == rag.GROQ_MODEL and "gsk" not in str(p)
    assert c.put("/settings/classify-provider", json={"provider": "groq"}).status_code == 204
    assert c.get("/providers").json()["classify"] == "groq"
    assert c.put("/settings/classify-provider", json={"provider": "gpt"}).status_code == 422
    assert c.delete("/settings/groq-key").status_code == 204 and saved["groq_api_key"] is None


def test_classify_uses_chosen_provider(monkeypatch):
    import rag
    monkeypatch.setattr(rag.db, "list_categories", lambda: [])
    settings = {"classify_provider": "groq"}
    monkeypatch.setattr(rag.db, "get_setting", settings.get)
    monkeypatch.setattr(rag, "claude_key", lambda: "k")
    monkeypatch.setattr(rag, "groq_key", lambda: "g")
    monkeypatch.setattr(rag, "classify_claude", lambda prompt: '{"category": "Architectures", "subcategory": "claude"}')
    monkeypatch.setattr(rag, "classify_groq", lambda prompt: '{"category": "Optimization", "subcategory": "groq"}')
    monkeypatch.setattr(rag, "CLASSIFIER", type("L", (), {"invoke": lambda self, p: type("R", (), {"content": '{"category": "Other", "subcategory": "local"}'})()})())
    assert rag.classify([Document("x")])["subcategory"] == "groq"
    settings["classify_provider"] = "local"
    assert rag.classify([Document("x")])["subcategory"] == "local"
    settings["classify_provider"] = "groq"
    monkeypatch.setattr(rag, "groq_key", lambda: None)  # chosen provider not configured -> local
    assert rag.classify([Document("x")])["subcategory"] == "local"


def test_classify_prefers_claude(monkeypatch):
    import rag
    monkeypatch.setattr(rag.db, "list_categories", lambda: [])
    monkeypatch.setattr(rag.db, "get_setting", lambda name: None)  # nothing chosen yet -> Claude
    docs = [Document("Deep Residual Learning")]
    monkeypatch.setattr(rag, "claude_key", lambda: "k")
    monkeypatch.setattr(rag, "classify_claude", lambda prompt: '{"category": "Architectures", "subcategory": "Residual Networks"}')
    assert rag.classify(docs) == {"category": "Architectures", "subcategory": "Residual Networks"}
    # Claude failure -> local model
    monkeypatch.setattr(rag, "classify_claude", lambda prompt: None)
    monkeypatch.setattr(rag, "CLASSIFIER", type("L", (), {"invoke": lambda self, p: type("R", (), {"content": '{"category": "Other", "subcategory": "x"}'})()})())
    assert rag.classify(docs)["category"] == "Other"


def test_figures(tmp_path, monkeypatch):
    import rag
    pdf = tmp_path / "f.pdf"
    make_pdf(pdf, ["Intro text only", "Some plot\nFigure 1: loss vs steps", "Fig. 2 accuracy"])
    assert rag.figure_pages(pdf) == [2, 3]
    assert rag.render_page(pdf, 2).startswith(b"\x89PNG")

    described = []
    monkeypatch.setattr(rag, "describe_page", lambda png: described.append(png) or (None if len(described) == 2 else "Figure 1: loss falls"))
    monkeypatch.setattr(rag, "store", lambda: type("S", (), {"get": lambda self, ids: {"ids": [], "documents": [], "metadatas": []}})())
    ids, docs = rag.load_figures(pdf, "pid")
    assert ids == ["pid-2-fig"] and docs[0].page_content == "Figure 1: loss falls"  # NONE page dropped
    assert docs[0].metadata == {"paper_id": "pid", "source": "f.pdf", "page": 2, "kind": "figure"}

    # cached descriptions skip the slow VLM
    described.clear()
    monkeypatch.setattr(rag, "store", lambda: type("S", (), {"get": lambda self, ids: {
        "ids": ["pid-2-fig"], "documents": ["From paper X.\n\ncached"], "metadatas": [{"context": "From paper X."}]}})())
    ids, docs = rag.load_figures(pdf, "pid")
    assert docs[0].page_content == "cached" and len(described) == 1  # context stripped; only page 3 re-described

    monkeypatch.setattr(rag, "VISION_MODEL", "")
    assert rag.load_figures(pdf, "pid") == ([], [])


def test_figure_endpoint_unknown(monkeypatch):
    from fastapi.testclient import TestClient
    import main
    monkeypatch.setattr(main.db, "get_paper", lambda pid: {"filename": "x.pdf", "pages": 3} if pid == "p" else None)
    c = TestClient(main.app)
    assert c.get("/figures/nope/1").status_code == 404
    assert c.get("/figures/p/9").status_code == 404  # page out of range
    assert c.get("/figures/p/1").status_code == 404  # PDF missing on disk


def test_ask_reports_claude_errors(monkeypatch):
    import httpx2
    from fastapi.testclient import TestClient
    import anthropic, main, rag
    monkeypatch.setattr(rag, "claude_key", lambda: "k")

    def no_credit(*a):
        req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.BadRequestError("Your credit balance is too low", response=httpx2.Response(400, request=req), body=None)
    monkeypatch.setattr(rag, "ask", no_credit)
    r = TestClient(main.app).post("/ask", json={"question": "q", "provider": "claude"})
    assert r.status_code == 502 and "credit balance is too low" in r.text


def test_contextualize(tmp_path, monkeypatch):
    import rag
    pdf = tmp_path / "p.pdf"
    make_pdf(pdf, ["Adam paper abstract", "Section 3 bias correction"])
    _, ids, docs = load_pdf(pdf)
    prompts = []
    monkeypatch.setattr(rag, "CONTEXTUALIZER", type("L", (), {
        "invoke": lambda self, p: prompts.append(p) or type("R", (), {"content": " From the Adam paper, section 3. "})()})())
    monkeypatch.setattr(rag, "store", lambda: type("S", (), {"get": lambda self, ids: {
        "ids": ids, "documents": ["cached ctx\n\nAdam paper abstract", "old ctx\n\nSection 3 OLD text"],
        "metadatas": [{"context": "cached ctx"}, {"context": "old ctx"}]}})())
    rag.contextualize(pdf, ids, docs)
    assert docs[0].page_content == "cached ctx\n\nAdam paper abstract"  # same text: reused, no LLM call
    assert docs[1].page_content == "From the Adam paper, section 3.\n\nSection 3 bias correction"  # text changed
    assert len(prompts) == 1 and "Adam paper abstract" in prompts[0] and '<page number="2">' in prompts[0]
    assert docs[1].metadata["context"] == "From the Adam paper, section 3."


def test_load_pdf_joins_hyphenated_words(tmp_path):
    pdf = tmp_path / "h.pdf"
    make_pdf(pdf, ["maximum en-\ntropy objective"])
    assert "maximum entropy objective" in load_pdf(pdf)[2][0].page_content


def test_retrieve_figure_number(monkeypatch):
    import rag
    text = [Document(f"text {i}", id=f"t{i}", metadata={"paper_id": "resnet"}) for i in range(6)]
    fig = lambda i, pid, body: Document(f"ctx\n\n{body}", id=i, metadata={"context": "ctx", "kind": "figure", "paper_id": pid})
    figs = [fig("lion1", "lion", "Figure 1: Lion vs AdamW"),        # more similar, but another paper
            fig("res10", "resnet", "Figure 10: other"),           # wrong number
            fig("res1", "resnet", "Figure 1: training error of plain nets")]
    calls = []

    def search(self, q, k, filter, where_document=None):
        calls.append((filter, where_document))
        return figs if where_document else text[:k]
    monkeypatch.setattr(rag, "store", lambda: type("S", (), {"similarity_search": search})())

    # Figure 1 of the paper the normal results point to, not Lion's Figure 1 nor ResNet's Figure 10
    assert [d.id for d in rag.retrieve("Que montre la Figure 1 de ResNet ?", 3)] == ["res1", "t0", "t1"]
    assert [d.id for d in rag.retrieve("Why clip the ratio?", 3)] == ["t0", "t1", "t2"]  # no figure ref: plain search
    rag.retrieve("fig. 1 ?", 3, category="Architectures")
    assert calls[-1][0] == {"$and": [{"kind": "figure"}, {"category": "Architectures"}]}
    assert {"$contains": "Fig. 1"} in calls[-1][1]["$or"]


def test_rerank_keeps_figure_first(monkeypatch):
    import rag
    monkeypatch.setattr(rag, "RERANK_MODEL", "fake")
    text = [Document(f"text {i}", id=f"t{i}", metadata={"paper_id": "resnet"}) for i in range(40)]
    fig1 = Document("ctx\n\nFigure 1: plain nets", id="fig1", metadata={"context": "ctx", "kind": "figure", "paper_id": "resnet"})
    asked = []

    def search(self, q, k, filter, where_document=None):
        asked.append(k)
        return [fig1] if where_document else text[:k]
    monkeypatch.setattr(rag, "store", lambda: type("S", (), {"similarity_search": search})())
    # fake cross-encoder: prefers higher chunk numbers
    monkeypatch.setattr(rag, "reranker", lambda: type("R", (), {
        "predict": lambda self, pairs, batch_size: [int(d.rsplit(" ", 1)[-1]) for _, d in pairs]})())

    assert [d.id for d in rag.retrieve("Why residual?", 3)] == ["t39", "t38", "t37"]  # reranked from 40 candidates
    assert asked[-1] == rag.RERANK_CANDIDATES
    assert [d.id for d in rag.retrieve("Que montre la Figure 1 de ResNet ?", 3)] == ["fig1", "t39", "t38"]


def test_rerank_falls_back_on_gpu_oom(monkeypatch):
    import torch
    import rag

    def oom():
        raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(rag, "reranker", oom)
    docs = [Document(f"text {i}", id=f"t{i}") for i in range(10)]
    assert [d.id for d in rag.rerank("q", docs, 3)] == ["t0", "t1", "t2"]  # vector order, no crash


def test_ask_returns_exact_passages(monkeypatch):
    import rag
    doc = Document("Situates the chunk.\n\nWe wish to know how E[vt] relates to E[g2]",
                   id="a-3-2", metadata={"source": "adam.pdf", "page": 3, "paper_id": "a", "context": "Situates the chunk."})
    monkeypatch.setattr(rag, "retrieve", lambda q, k, c: [doc])
    monkeypatch.setattr(rag, "CHAIN", type("C", (), {"invoke": lambda self, x: "answer"})())
    logged = {}
    monkeypatch.setattr(rag.db, "log_query", lambda q, a, sources, m: logged.setdefault("sources", sources) and 1)
    [src] = rag.ask("q")["sources"]
    assert src["text"] == "We wish to know how E[vt] relates to E[g2]"  # generated context stripped
    assert "context" not in src and logged["sources"] == [src]  # history keeps the passage too
