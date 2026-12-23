"""Time the retrieval-only backend (no language model).

Each of the 40 evaluation questions is answered with LLM_BACKEND=retrieval
through the production answer_question() path (query preparation, embedding,
search, passage selection).  All questions run in one process, as in a
session; the first query also loads the embedding model and the index, so it
is reported separately.

    GSAS_QUERY_DATA_DIR=~/.GSASII/query_gsas2_v044 \
    python evaluation/latency_retrieval_only.py --out evaluation/latency_retrieval_only_m1max.json
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["LLM_BACKEND"] = "retrieval"

import gsas_query  # noqa: E402
from gsas_query import rag  # noqa: E402

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    qs = json.loads((HERE / "questions_v042.json").read_text())["questions"]
    times = []
    for q in qs:
        t = time.perf_counter()
        r = rag.answer_question(q["question"], [])
        times.append(round(time.perf_counter() - t, 3))
        assert r["backend"] == "retrieval", r["backend"]
    later = times[1:]
    out = {
        "version": gsas_query.__version__,
        "machine": platform.machine(), "processor": platform.processor(),
        "index": os.environ.get("GSAS_QUERY_DATA_DIR", ""),
        "first_query_s": times[0],
        "later_median_s": round(statistics.median(later), 3),
        "later_max_s": max(later),
        "per_query_s": times,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "per_query_s"})


if __name__ == "__main__":
    main()
