"""Re-embed every passage with its page title and section heading prepended
("contextual" chunk embeddings).  The passage text itself is unchanged; only
the text given to the embedding model differs.  Writes
cache/embeddings_contextual.npy in the same row order as the base cache.
"""
import time

import numpy as np

from common import CACHE, embedder, load_corpus

BATCH = 32


def header(meta):
    title = (meta.get("title") or "").strip()
    section = (meta.get("section") or "").strip()
    if section and section != title:
        return f"{title} | {section}\n"
    return f"{title}\n"


def main():
    ids, docs, metas, _ = load_corpus()
    texts = [header(m) + d for d, m in zip(docs, metas)]
    ef = embedder()
    out = []
    t0 = time.time()
    for b in range(0, len(texts), BATCH):
        out.extend(ef(texts[b:b + BATCH]))
        if (b // BATCH) % 20 == 0:
            print(f"{b + BATCH}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    np.save(CACHE / "embeddings_contextual.npy", np.asarray(out, dtype=np.float32))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
