"""Shared helpers for the 0.4.2 retrieval and latency experiments.

The 0.4.2 index (~/.GSASII/query_gsas2_v042) is read once and cached here as
numpy arrays, so every retrieval variant is scored from the same passages
and vectors.  The index itself is only read, never modified.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

INDEX_DIR = Path.home() / ".GSASII" / "query_gsas2_v042"
os.environ.setdefault("GSAS_QUERY_DATA_DIR", str(INDEX_DIR))

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)


def load_corpus():
    """Return (ids, docs, metas, embeddings) for every chunk in the index."""
    f_emb = CACHE / "embeddings_base.npy"
    f_meta = CACHE / "corpus.json"
    if f_emb.exists() and f_meta.exists():
        data = json.loads(f_meta.read_text())
        return data["ids"], data["docs"], data["metas"], np.load(f_emb)
    import chromadb
    client = chromadb.PersistentClient(path=str(INDEX_DIR / "chroma_db"))
    col = client.get_collection("gsasii_docs")
    got = col.get(include=["documents", "metadatas", "embeddings"])
    ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
    emb = np.asarray(got["embeddings"], dtype=np.float32)
    f_meta.write_text(json.dumps({"ids": ids, "docs": docs, "metas": metas}))
    np.save(f_emb, emb)
    return ids, docs, metas, emb


def embedder():
    from gsas_query._embed import get_embedding_function
    return get_embedding_function()


def load_questions(name):
    p = Path(name)
    if not p.is_absolute():
        p = HERE.parent / name if (HERE.parent / name).exists() else HERE / name
    return json.loads(p.read_text())["questions"]


def _match(url, gt):
    return (url.rstrip("/") == gt.rstrip("/")
            or url.startswith(gt.rstrip("/"))
            or gt.startswith(url.rstrip("/")))


def first_hit_rank(urls, gt_urls):
    """1-based rank of the first retrieved page matching the ground truth
    (same rule as evaluation/eval_production_nomic.py), or None."""
    for i, url in enumerate(urls, 1):
        if any(_match(url, gt) for gt in gt_urls):
            return i
    return None


CATS = ["Rietveld", "Sequential", "Structure", "Calibration", "Scripting", "Export"]


def score(ranks_by_q, questions):
    """ranks_by_q: {qid: rank or None}.  Returns summary dict."""
    out = {}
    groups = {"All": questions}
    for c in CATS:
        groups[c] = [q for q in questions if q["category"] == c]
    for name, qs in groups.items():
        if not qs:
            continue
        rs = [ranks_by_q[q["id"]] for q in qs]
        n = len(rs)
        out[name] = {
            "n": n,
            "recall@1": round(sum(r is not None and r <= 1 for r in rs) / n, 3),
            "recall@3": round(sum(r is not None and r <= 3 for r in rs) / n, 3),
            "recall@6": round(sum(r is not None and r <= 6 for r in rs) / n, 3),
            "mrr": round(sum(1.0 / r for r in rs if r is not None and r <= 6) / n, 3),
        }
    return out
