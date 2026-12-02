"""Runs the Streamlit script headless against a fake API."""
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PAPER = {"id": "p1", "filename": "adam.pdf", "title": "Adam", "pages": 15, "chunks": 40,
         "category": "Optimizers", "subcategory": "Adaptive Methods"}
NOTE = {"id": 1, "body": "Bias correction matters early.", "paper_id": "p1", "query_id": None,
        "title": "Adam", "filename": "adam.pdf", "question": None, "created_at": "2026-12-01T09:30:00+00:00"}
ANSWER = {"query_id": 7, "answer": "It applies decay directly to weights \\(w\\) [adam.pdf p.3].\n\\[\nv_t\n\\]",
          "sources": [{"source": "adam.pdf", "page": 3, "paper_id": "p1", "text": "AdamW decouples weight decay."},
                      {"source": "adam.pdf", "page": 5, "paper_id": "p1", "kind": "figure", "text": "Figure 2: loss curves"}]}
# 1x1 PNG
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")


class Resp:
    ok, status_code, text = True, 200, ""

    def __init__(self, data, content=b"# Paper notes"):
        self.data, self.content = data, content

    def json(self):
        return self.data


def run_with_fake_api():
    calls = []

    def fake(method, url, **kw):
        path = url.split(":8000", 1)[1]
        calls.append((method, path, kw.get("json")))
        if path.startswith("/figures/"):
            return Resp(None, PNG)
        return Resp({("GET", "/papers"): [PAPER], ("GET", "/notes"): [NOTE], ("GET", "/queries"): [],
                     ("POST", "/ask"): ANSWER,
                     ("GET", "/providers"): {"local": "llama3.1:8b", "claude": "claude-opus-5-5", "claude_key": "ui"}, ("POST", "/notes"): {}}.get((method, path)))

    at = AppTest.from_file("app.py", default_timeout=30)
    return at, calls, patch("requests.request", fake)


def test_ask_and_note_on_answer():
    at, calls, fake = run_with_fake_api()
    with fake:
        at.run()
        assert not at.exception
        assert any("Bias correction" in m.value for m in at.markdown)  # notes listed

        at.text_area[0].input("How does AdamW work?").run()  # browser reruns on blur, enabling Ask
        at.button(key="ask").click().run()
        assert any("decay directly to weights $w$" in m.value and "$$\nv_t\n$$" in m.value for m in at.markdown)

        note_box = next(t for t in at.text_area if t.label == "Note on this answer")
        note_box.input("Check eq. 4")
        next(b for b in at.button if b.label == "Save note").click().run()

    assert ("POST", "/ask", {"question": "How does AdamW work?", "k": 6, "provider": "local"}) in calls
    assert ("POST", "/notes", {"body": "Check eq. 4", "query_id": 7}) in calls
    assert [e.label for e in at.expander if "adam.pdf" in e.label] == ["1. adam.pdf — p.3", "2. adam.pdf — p.5 (figure)"]
    assert [c.value for c in at.code] == ["AdamW decouples weight decay.", "Figure 2: loss curves"]  # exact passages shown
    assert ("GET", "/figures/p1/5", None) in calls and ("GET", "/figures/p1/3", None) not in calls
    assert at.radio[0].options == ["Local (llama3.1:8b)", "Claude (claude-opus-5-5)"]
    assert not at.exception


def test_connect_claude_key():
    calls = []

    def fake(method, url, **kw):
        path = url.split(":8000", 1)[1]
        calls.append((method, path, kw.get("json")))
        return Resp({("GET", "/papers"): [], ("GET", "/notes"): [], ("GET", "/queries"): [],
                     ("GET", "/providers"): {"local": "llama3.1:8b", "claude": None, "claude_key": None}}.get((method, path)))

    at = AppTest.from_file("app.py", default_timeout=30)
    with patch("requests.request", fake):
        at.run()
        assert at.radio[0].options == ["Local (llama3.1:8b)"]  # no Claude choice without a key
        key_box = next(t for t in at.text_input if t.label == "Anthropic API key")
        key_box.input(" sk-ant-123456789 ")
        next(b for b in at.button if b.label == "Connect").click().run()
    assert ("PUT", "/settings/anthropic-key", {"key": "sk-ant-123456789"}) in calls
