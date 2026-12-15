# Retrieval and latency experiments for 0.4.2

These experiments test whether retrieval accuracy and response time could be
improved further during the 0.4.2 revision, after the word-boundary chunker
was in place. They were run on 2026-12-14 against an index built with that
chunker (`~/.GSASII/query_gsas2_v042`: December 2026 documentation, 5,818
passages, 334 pages). The index was only read.

## Question sets

- `../questions_v042.json`: the 40 questions used in the paper, with the
  answer key updated for the December documentation.
- `questions_heldout.json`: 24 new questions, written for this experiment by
  an AI agent (Claude) that had not seen the retrieval methods, and not yet
  reviewed by a GSAS-II expert. It is a development check, not part of the
  evaluation reported in the paper. Each question
  lists every page that contains its answer, with a supporting quote. Most
  list several pages (about 4 on average), so hits are easier and absolute
  recall is higher than on the 40-question set. Compare methods within one
  set, not across sets.

## Retrieval (`retrieval_variants.py`)

All variants are scored with the hit rule from
`../eval_production_nomic.py`, using exact cosine search in numpy.
ChromaDB's approximate search gives marginally different ranks: the
production run with that index gave 0.325 / 0.725 / 0.850 / 0.529 on the 40-question
set against 0.300 / 0.750 / 0.850 / 0.520 here, with the same six misses.
The parameters were fixed before any variant was run, and every variant
that was run is in `results_dev.json` and `results_heldout.json`.

| Variant | 40-question set: R@1 / R@3 / R@6 / MRR | Held-out set (24): R@1 / R@3 / R@6 / MRR |
|---|---|---|
| Embeddings (method before these experiments) | 0.300 / 0.750 / 0.850 / 0.520 | 0.708 / 0.875 / 0.917 / 0.795 |
| + BM25 fusion (RRF, k=60) | 0.425 / 0.775 / 0.950 / 0.621 | 0.708 / 0.875 / 0.917 / 0.792 |
| + BM25 fusion + cross-encoder rerank | 0.775 / 0.925 / 0.925 / 0.842 | 0.667 / 0.833 / 0.917 / 0.762 |
| Title and section embedded with each passage | 0.725 / 0.925 / 0.975 / 0.827 | 0.750 / 0.917 / 0.917 / 0.833 |
| Title/section + fusion + rerank | 0.800 / 0.925 / 0.975 / 0.865 | 0.625 / 0.833 / 0.875 / 0.724 |

The rows use a pool of 30 passages, except the two reranked rows, which use
a pool of 60. A pool of 60 or 100 passages made no difference to the
embedding-only variants.

**Findings**
- **Title and section embedded with each passage.** The page title and
  section heading are prepended to the text given to the embedding model.
  The stored passage is unchanged, and nothing changes at query time.
  This is the only variant that improves both sets. Per question, it
  improves 23 of the 40 and worsens 4; on the held-out set it improves 6
  and worsens 3. The gain on the 40-question set is probably inflated,
  because many of those questions name a tutorial's topic much as its
  title does.
- **BM25 fusion and cross-encoder reranking.** Both looked large on the
  40-question set but did not carry over to the held-out set; reranking
  made it worse. Reranking also adds about 1.2 s per query on the CPU.
  Neither is adopted.

`embed_contextual.py` produced the title/section embeddings
(`cache/embeddings_contextual.npy`). The `cache/` directory is a local
derivative of the index and is not committed.

## Latency (`latency_variants.py`)

The model is Llama 3.2 3B Instruct Q4_K_M on an Apple M1 Max, run through
the real `answer_question()` path with streaming generation. Each
configuration runs in a fresh process; the first query includes loading the
models. Values below are medians over the five later queries.

| Setting | CPU: first text / total / tokens per s | GPU: first text / total / tokens per s |
|---|---|---|
| Before (llama-cpp defaults) | 12.7 s / 30.8 s / 17.5 | 2.0 s / 6.3 s / 63.9 |
| Flash attention + 8 threads | 9.6 s / 30.3 s / 15.3 | 2.0 s / 6.0 s / 73.9 |
| Flash attention, 8 threads for the prompt only | 9.2 s / 25.9 s* / 15.9 | n/a |
| 8 threads for the prompt only, no flash attention | 13.0 s / 30.8 s / 17.7 | 2.0 s / 6.4 s / 63.1 |
| Flash attention + 8 threads + prompt lookup | 10.8 s / 41.9 s / 9.1 | 2.5 s / 8.1 s / 47.4 |

\* Shorter answers in that run (median 190 words against 221), so its total
is not comparable with the other rows.

The source files are `latency_variants_m1max.json`,
`latency_batch_threads_m1max.json` and
`latency_batch_threads_noflash_m1max.json`.

**Findings**
- **Streaming.** Today the user waits for the whole answer. With streaming,
  text would start appearing after about 10–13 s on the CPU and 2 s on the
  GPU, instead of after 26–31 s and 6 s.
- **Flash attention.** It makes reading the prompt faster on the CPU, so
  text appears about 3.4 s sooner. Generation is about 9% slower, so the
  total time barely changes. On the GPU it is faster throughout. Thread
  count alone has no effect.
- **Prompt-lookup decoding.** It is slower in llama-cpp-python 0.3.38,
  because it needs `logits_all=True`. Not adopted.
- **Cold start.** The first-query times here (about 30 s on the CPU) are
  lower than the 47 s in `../latency_llama32_3b_cpu_m1max.json`, because the
  model files were already in the operating system's file cache. The 47 s
  figure is the true cold start.
