"""Tests for the 0.4.2 changes: passages embedded with their title and section,
streamed answers, and the flash-attention option."""
import sys
import types

import pytest

from gsas_query import ingest, rag


# ── Passage text given to the embedding model ─────────────────────────────────

def test_embedding_text_prepends_title_and_section():
    assert (ingest.embedding_text("Sequential refinement", "Copy params", "Select all.")
            == "Sequential refinement | Copy params\nSelect all.")


def test_embedding_text_does_not_repeat_a_section_equal_to_the_title():
    assert ingest.embedding_text("Phase Data", "Phase Data", "x") == "Phase Data\nx"
    assert ingest.embedding_text("Phase Data", "", "x") == "Phase Data\nx"
    assert ingest.embedding_text("", "", "x") == "x"


def test_ingest_embeds_headed_text_but_stores_the_plain_passage(monkeypatch):
    html = ("<html><body><h1>Intro</h1><p>" + "Refine the background first. " * 6
            + "</p></body></html>")

    class Resp:
        text = html
        def raise_for_status(self):
            pass

    monkeypatch.setitem(sys.modules, "requests",
                        types.SimpleNamespace(get=lambda url, timeout: Resp()))
    embedded, stored = [], {}

    def model(texts):
        embedded.extend(texts)
        return [[0.0] * 3 for _ in texts]

    class Collection:
        def upsert(self, ids, documents, embeddings, metadatas):
            stored["docs"] = documents

    ingest.ingest_html_source(
        {"url": "u", "title": "Tutorial", "category": "Tutorials"}, Collection(), model)
    assert embedded and all(t.startswith("Tutorial | Intro\n") for t in embedded)
    assert stored["docs"] and not any(d.startswith("Tutorial") for d in stored["docs"])


def test_old_index_with_other_passage_format_is_not_extended(monkeypatch, tmp_path):
    import chromadb
    from gsas_query import _embed
    monkeypatch.setattr(ingest, "get_chroma_path", lambda: str(tmp_path))
    monkeypatch.setattr(_embed, "get_model_id", lambda: "m")
    client = chromadb.PersistentClient(path=str(tmp_path))
    old = client.create_collection(ingest.COLLECTION_NAME,
                                   metadata={"hnsw:space": "cosine", "embedding_model": "m"})
    old.add(ids=["a"], documents=["d"], embeddings=[[0.1, 0.2]])
    with pytest.raises(RuntimeError, match="--reset"):
        ingest.get_collection()
    col = ingest.get_collection(reset=True)
    assert col.metadata["passage_format"] == ingest.PASSAGE_FORMAT


# ── Streaming ─────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_rag(monkeypatch):
    monkeypatch.setattr(rag, "_effective_backend", lambda: "llama_cpp")
    monkeypatch.setattr(rag, "_get_vocabulary", lambda: None)
    monkeypatch.setattr(rag, "_retrieve", lambda q: (
        "[1] context", [{"title": "T", "section": "S", "url": "u", "category": "",
                         "relevance": 1.0}],
        {"1": {"title": "T", "section": "S", "url": "u", "relevance": 1.0}},
        ["Refine the background with a Chebyshev polynomial."]))


def test_answer_question_streams_pieces_and_returns_the_full_answer(monkeypatch, fake_rag):
    def fake_llama(messages, system=rag.SYSTEM_PROMPT, max_tokens=None, on_token=None):
        pieces = ["Refine the background ", "with a Chebyshev polynomial."]
        for p in pieces:
            if on_token:
                on_token(p)
        return "".join(pieces)

    monkeypatch.setattr(rag, "_answer_llama_cpp", fake_llama)
    got = []
    result = rag.answer_question("How do I fit the background?", [], on_token=got.append)
    assert got == ["Refine the background ", "with a Chebyshev polynomial."]
    assert result["answer"].startswith("Refine the background with a Chebyshev polynomial.")


def test_answer_question_without_callback_is_unchanged(monkeypatch, fake_rag):
    seen = {}

    def fake_llama(messages, system=rag.SYSTEM_PROMPT, max_tokens=None, on_token=None):
        seen["on_token"] = on_token
        return "Refine the background with a Chebyshev polynomial."

    monkeypatch.setattr(rag, "_answer_llama_cpp", fake_llama)
    rag.answer_question("How do I fit the background?", [])
    assert seen["on_token"] is None


def test_llama_cpp_backend_streams_deltas(monkeypatch):
    class FakeLlama:
        def create_chat_completion(self, messages, max_tokens, stream=False):
            assert stream
            return iter([{"choices": [{"delta": {"role": "assistant"}}]},
                         {"choices": [{"delta": {"content": "Hel"}}]},
                         {"choices": [{"delta": {"content": "lo"}}]}])

    monkeypatch.setenv("LLAMA_CPP_MODEL", "/x.gguf")
    monkeypatch.setattr(rag, "_get_llama", lambda path, n_ctx: FakeLlama())
    got = []
    assert rag._answer_llama_cpp([{"role": "user", "content": "q"}], on_token=got.append) == "Hello"
    assert got == ["Hel", "lo"]


# ── Flash attention ───────────────────────────────────────────────────────────

def _fake_llama_module(monkeypatch, with_flash):
    calls = {}

    if with_flash:
        class Llama:
            def __init__(self, model_path, n_ctx, n_gpu_layers=0, verbose=True,
                         flash_attn=False):
                calls.update(flash_attn=flash_attn)
    else:
        class Llama:
            def __init__(self, model_path, n_ctx, n_gpu_layers=0, verbose=True):
                calls.update(flash_attn=None)

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=Llama))
    rag._get_llama.cache_clear()
    return calls


@pytest.mark.parametrize("with_flash,env,expected", [
    (True, None, True), (True, "0", False), (False, None, None)])
def test_flash_attention_option(monkeypatch, with_flash, env, expected):
    calls = _fake_llama_module(monkeypatch, with_flash)
    if env is None:
        monkeypatch.delenv("LLAMA_CPP_FLASH_ATTN", raising=False)
    else:
        monkeypatch.setenv("LLAMA_CPP_FLASH_ATTN", env)
    rag._get_llama("/x.gguf", 512)
    rag._get_llama.cache_clear()
    assert calls["flash_attn"] is expected


def test_same_page_passage_added_without_changing_pages():
    from gsas_query.rag import _add_same_page_passages
    docs = ["bkg: debye equation", "book: debye", "bkg: actions, enter R",
            "tutorial", "other", "more", "bkg: menu"]
    metas = [{"url": "bkg", "section": "Debye"}, {"url": "book", "section": "11.1.2"},
             {"url": "bkg", "section": "Actions:"}, {"url": "tut", "section": "s"},
             {"url": "o", "section": "s"}, {"url": "m", "section": "s"},
             {"url": "bkg", "section": "Menu"}]
    top = [0, 1, 3, 4, 5]
    out = _add_same_page_passages(top, docs, metas)
    assert "[Same page, section: Actions:]\nbkg: actions, enter R" in out[0]
    assert "bkg: menu" not in out[0]          # ranked below TOP_K, one per page
    assert out[1:] == docs[1:]                # other pages untouched
