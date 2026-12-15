"""Score retrieval variants on the evaluation questions, page-level, with the
same hit rule as evaluation/eval_production_nomic.py.

Variants (all parameters fixed in advance, standard values; every variant
that is run is written to the output, not only the best):

  dense      cosine similarity on nomic embeddings (production method)
  ctx        same, but passages embedded with "title | section" prepended
  +bm25      reciprocal-rank fusion (k=60) of the dense ranking and a BM25
             ranking (k1=1.2, b=0.75) over title + section + passage text
  pool N     number of top passages taken before keeping one per page
  +rerank    the top 40 fused passages re-scored by a cross-encoder
             (cross-encoder/ms-marco-MiniLM-L6-v2), then one per page

Usage:  python retrieval_variants.py --questions questions_v042.json --out results_dev.json
"""
import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from common import CACHE, HERE, embedder, first_hit_rank, load_corpus, load_questions, score

TOP_K = 6
RRF_K = 60
BM25_K1, BM25_B = 1.2, 0.75
RERANK_N = 40

STOP = set("""a an and are as at be by can do does for from how i if in into is it its
me my of on or so that the their then there these this to use used using was what
when where which while who why will with would you your""".split())


def tokens(text):
    toks = []
    for t in re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", text.lower()):
        if t in STOP:
            continue
        toks.append(t)
        if "_" in t:                      # also index the parts of identifiers
            toks.extend(p for p in t.split("_") if p and p not in STOP)
    return toks


class BM25:
    def __init__(self, texts):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings = {}
        for i, d in enumerate(self.docs):
            for t, f in d.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query):
        s = np.zeros(len(self.docs))
        for t in set(tokens(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                s[i] += idf * f * (BM25_K1 + 1) / (
                    f + BM25_K1 * (1 - BM25_B + BM25_B * self.len[i] / self.avg))
        return s


class CrossEncoder:
    REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        d = CACHE / "reranker"
        model = hf_hub_download(self.REPO, "onnx/model.onnx", local_dir=d)
        tok = hf_hub_download(self.REPO, "tokenizer.json", local_dir=d)
        self.tok = Tokenizer.from_file(tok)
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def __call__(self, query, passages):
        enc = self.tok.encode_batch([(query, p) for p in passages])
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        return self.sess.run(None, feed)[0][:, 0]


def header(m):
    title, section = (m.get("title") or "").strip(), (m.get("section") or "").strip()
    return f"{title} | {section}" if section and section != title else title


def one_per_page(order, metas, k=TOP_K):
    seen, urls = set(), []
    for i in order:
        u = metas[i]["url"]
        if u not in seen:
            seen.add(u)
            urls.append(u)
            if len(urls) == k:
                break
    return urls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="questions_v042.json")
    ap.add_argument("--out", default=str(HERE / "results_dev.json"))
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    ids, docs, metas, emb_base = load_corpus()
    f_ctx = CACHE / "embeddings_contextual.npy"
    embs = {"dense": emb_base}
    if f_ctx.exists():
        embs["ctx"] = np.load(f_ctx)
    full = [header(m) + "\n" + d for d, m in zip(docs, metas)]
    bm25 = BM25(full)
    ce = None if args.no_rerank else CrossEncoder()

    questions = load_questions(args.questions)
    ef = embedder()
    qvec = {q["id"]: np.asarray(ef.embed_query(q["question"]), dtype=np.float32)
            for q in questions}

    variants = {}
    timing = {}

    def add(name, qid, urls):
        variants.setdefault(name, {})[qid] = first_hit_rank(urls, gt[qid])

    gt = {q["id"]: q["ground_truth_urls"] for q in questions}
    for q in questions:
        qid, text = q["id"], q["question"]
        bm = bm25.scores(text)
        bm_order = np.argsort(-bm)
        for ename, E in embs.items():
            sim = E @ qvec[qid]
            d_order = np.argsort(-sim)
            for pool in (30, 60, 100):
                add(f"{ename} pool{pool}", qid, one_per_page(d_order[:pool], metas))
                # reciprocal-rank fusion of the two rankings, each cut at `pool`
                fused = {}
                for r, i in enumerate(d_order[:pool]):
                    fused[i] = fused.get(i, 0) + 1 / (RRF_K + r + 1)
                for r, i in enumerate(bm_order[:pool]):
                    if bm[i] > 0:
                        fused[i] = fused.get(i, 0) + 1 / (RRF_K + r + 1)
                f_order = sorted(fused, key=fused.get, reverse=True)
                add(f"{ename}+bm25 pool{pool}", qid, one_per_page(f_order, metas))
                if ce is not None and pool == 60:
                    cand = f_order[:RERANK_N]
                    t0 = time.perf_counter()
                    s = ce(text, [full[i] for i in cand])
                    timing.setdefault(f"{ename}+bm25+rerank", []).append(time.perf_counter() - t0)
                    r_order = [cand[j] for j in np.argsort(-s)]
                    add(f"{ename}+bm25 pool60+rerank", qid, one_per_page(r_order, metas))
        add("bm25 only", qid, one_per_page(bm_order[:100], metas))

    results = {}
    print(f"{'variant':<28} {'R@1':>6} {'R@3':>6} {'R@6':>6} {'MRR':>6}   misses@6")
    for name, ranks in variants.items():
        s = score(ranks, questions)
        misses = [qid for qid, r in ranks.items() if r is None or r > 6]
        results[name] = {"summary": s, "ranks": ranks, "misses_at_6": misses}
        a = s["All"]
        print(f"{name:<28} {a['recall@1']:>6.3f} {a['recall@3']:>6.3f} "
              f"{a['recall@6']:>6.3f} {a['mrr']:>6.3f}   {misses}")
    for k, v in timing.items():
        print(f"rerank time ({k}): median {np.median(v):.3f}s, max {max(v):.3f}s")
    Path(args.out).write_text(json.dumps({
        "questions": args.questions,
        "parameters": {"top_k": TOP_K, "rrf_k": RRF_K, "bm25_k1": BM25_K1,
                       "bm25_b": BM25_B, "rerank_n": RERANK_N,
                       "reranker": CrossEncoder.REPO},
        "rerank_seconds": {k: [round(x, 4) for x in v] for k, v in timing.items()},
        "variants": results}, indent=1, default=str))
    print("saved", args.out)


if __name__ == "__main__":
    main()
