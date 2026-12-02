"""Streamlit UI for the Paper Analyser API."""
import os
import re

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8001")

st.set_page_config(page_title="Paper Analyser", page_icon="📄", layout="wide")


def latex(text: str) -> str:
    """Streamlit renders only $...$ / $$...$$; some models (gpt-oss) write \\( \\) and \\[ \\]."""
    text = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", text, flags=re.S)
    return re.sub(r"\\\((.+?)\\\)", r"$\1$", text, flags=re.S)


def api(method: str, path: str, **kw) -> requests.Response:
    # Long timeout: a local LLM on CPU can take minutes to answer.
    kw.setdefault("timeout", 600)
    r = requests.request(method, f"{API}{path}", **kw)
    if not r.ok:
        st.error(f"API error {r.status_code}: {r.text}")
        st.stop()
    return r


# ---- Sidebar: papers -------------------------------------------------------
with st.sidebar:
    st.header("Papers")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Index uploaded PDFs", key="index_uploads"):
        for f in uploads:
            with st.spinner(f"Indexing {f.name}…"):
                p = api("POST", "/ingest", files={"file": (f.name, f.getvalue(), "application/pdf")},
                        timeout=3600).json()  # first indexing writes a context per chunk: minutes per paper
            st.success(f"{p['filename']}: {p['chunks']} chunks, {p.get('figures', 0)} figure pages → {p['category']} / {p['subcategory'] or '—'}")
    if st.button("Index ./papers folder", key="index_folder"):
        with st.spinner("Indexing folder…"):
            st.success(f"Indexed {len(api('POST', '/ingest/folder', timeout=4 * 3600).json())} papers")

    models = api("GET", "/providers").json()
    for p, name, path, env, label, where in [
        ("claude", "Claude", "anthropic-key", "ANTHROPIC_API_KEY", "Anthropic API key", "platform.claude.com → API keys"),
        ("groq", "Groq", "groq-key", "GROQ_API_KEY", "Groq API key", "console.groq.com → API Keys"),
    ]:
        with st.expander(name + (" ✅" if models.get(p) else " (not connected)")):
            if models.get(f"{p}_key") == "ui":
                st.caption(f"Connected · {models[p]}")
                if st.button("Remove key", key=f"remove_{p}_key"):
                    api("DELETE", f"/settings/{path}")
                    st.rerun()
            elif models.get(f"{p}_key") == "env":
                st.caption(f"Using {env} from the server environment.")
            else:
                with st.form(f"{p}_key", clear_on_submit=True):
                    key = st.text_input(label, type="password", help=f"From {where}")
                    if st.form_submit_button("Connect") and key.strip():
                        api("PUT", f"/settings/{path}", json={"key": key.strip()})
                        st.rerun()

    available = [p for p in ("local", "groq", "claude") if models.get(p)]
    saved = models.get("classify", "claude")
    choice = st.selectbox("Classify new papers with", available, index=available.index(saved) if saved in available else 0,
                          format_func=lambda p: f"{p.capitalize()} ({models[p]})",
                          help="Falls back to the local model if the chosen one fails.")
    if choice != saved:
        api("PUT", "/settings/classify-provider", json={"provider": choice})

    papers = api("GET", "/papers").json()
    paper_names = {p["id"]: p["title"] or p["filename"] for p in papers}
    st.subheader(f"Indexed ({len(papers)})")
    tree = {}  # category -> subcategory -> papers (API already sorts by category, subcategory)
    for p in papers:
        tree.setdefault(p.get("category") or "Uncategorized", {}).setdefault(p.get("subcategory") or "Other", []).append(p)
    for cat, subs in tree.items():
        with st.expander(f"{cat} ({sum(map(len, subs.values()))})"):
            for sub, ps in subs.items():
                st.markdown(f"**{sub}**")
                for p in ps:
                    st.caption(f"{paper_names[p['id']]} · {p['pages']} pages · {p['chunks']} chunks")


def paper_label(pid):
    return "—" if pid is None else paper_names[pid]


ask_tab, notes_tab, history_tab = st.tabs(["Ask", "Notes", "History"])

# ---- Ask --------------------------------------------------------------------
with ask_tab:
    question = st.text_area("Question", placeholder="How does AdamW decouple weight decay?")
    k = st.slider("Excerpts to retrieve", 1, 30, 6)
    cat = st.selectbox("Search in", [None, *tree], format_func=lambda c: "All categories" if c is None else c)
    provider = st.radio(
        "Model", [p for p in ("local", "groq", "claude") if models.get(p)], horizontal=True,
        format_func=lambda p: f"{p.capitalize()} ({models[p]})",
        help="Groq and Claude send the question excerpts to their servers.",
    )
    if st.button("Ask", type="primary", key="ask", disabled=not question.strip()):
        with st.spinner("Thinking…"):
            body = {"question": question, "k": k, "provider": provider, **({"category": cat} if cat else {})}
            st.session_state.result = api("POST", "/ask", json=body).json()

    res = st.session_state.get("result")
    if res:
        st.markdown(latex(res["answer"]))
        if res.get("model"):
            st.caption(f"Answered by {res['model']}")
        st.markdown(f"**Sources ({len(res['sources'])})**")
        for i, s in enumerate(res["sources"], 1):  # expanders can't nest, so one per source
            figure = s.get("kind") == "figure"
            with st.expander(f"{i}. {s['source']} — p.{s['page']}{' (figure)' * figure}"):
                if figure:
                    st.image(api("GET", f"/figures/{s['paper_id']}/{s['page']}").content)
                    st.caption("Description generated by the vision model (what the answer model read):")
                if s.get("text"):  # older history entries have no text
                    st.code(s["text"], language=None, wrap_lines=True)
        if res.get("query_id"):
            with st.form("note_on_answer", clear_on_submit=True):
                body = st.text_area("Note on this answer")
                if st.form_submit_button("Save note"):
                    if body.strip():
                        api("POST", "/notes", json={"body": body, "query_id": res["query_id"]})
                        st.success("Note saved")
                    else:
                        st.warning("Note is empty")

# ---- Notes ------------------------------------------------------------------
with notes_tab:
    with st.form("new_note", clear_on_submit=True):
        body = st.text_area("New note")
        pid = st.selectbox("Paper (optional)", [None, *paper_names], format_func=paper_label)
        if st.form_submit_button("Save note"):
            if body.strip():
                api("POST", "/notes", json={"body": body, "paper_id": pid})
                st.success("Note saved")
            else:
                st.warning("Note is empty")

    flt = st.selectbox("Show notes for", [None, *paper_names], format_func=lambda i: "All papers" if i is None else paper_names[i])
    params = {"paper_id": flt} if flt else {}
    notes = api("GET", "/notes", params=params).json()
    st.download_button(
        "Export as Markdown", api("GET", "/notes/export", params=params).content,
        file_name="notes.md", mime="text/markdown", disabled=not notes,
    )
    for n in reversed(notes):
        with st.container(border=True):
            meta = [n["created_at"][:16].replace("T", " ")]
            if n["paper_id"]:
                meta.append(f"📄 {n['title'] or n['filename']}")
            if n["question"]:
                meta.append(f"❓ {n['question']}")
            st.caption(" · ".join(meta))
            st.markdown(n["body"])
    if not notes:
        st.info("No notes yet.")

# ---- History ----------------------------------------------------------------
with history_tab:
    for q in api("GET", "/queries", params={"limit": 50}).json():
        with st.expander(f"{q['asked_at'][:16].replace('T', ' ')} — {q['question']}"):
            st.markdown(latex(q["answer"]))
            st.caption(", ".join(f"{s['source']} p.{s['page']}" for s in q["sources"]))
