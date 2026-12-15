"""
End-to-end latency of the llama-cpp-python backend, as used when the
assistant is launched from GSAS-II.

Each run is a fresh process, so the first query includes loading the
embedding model, the index and the language model, as a user experiences
it.  Later queries reuse the loaded models.  Timings go through the real
answer_question() code path (retrieval, generation, citation processing).

    LLAMA_CPP_MODEL=/path/to/Llama-3.2-3B-Instruct-Q4_K_M.gguf \\
        python evaluation/latency_llama_cpp.py [--gpu] [--out results.json]

--gpu offloads all layers to the GPU (Metal on Apple silicon); without it
the run matches GSAS-II's default, which runs on the CPU only.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

QUESTIONS = [
    "How do you set a value of fprime for an atom?",   # Referee 1's query
    "How do I set up a sequential refinement?",
    "How do I refine the background with a Chebyshev polynomial?",
    "What does Mustrain describe and how do I refine it?",
    "How do I export a CIF file after a Rietveld refinement?",
    "How do I calibrate an area detector with a LaB6 standard?",
]


def run(gpu: bool) -> dict:
    os.environ["LLM_BACKEND"] = "llama_cpp"
    from gsas_query import rag

    if gpu:
        from functools import lru_cache

        @lru_cache(maxsize=1)
        def _get_llama_gpu(model_path, n_ctx):
            from llama_cpp import Llama
            return Llama(model_path=model_path, n_ctx=n_ctx, n_gpu_layers=-1, verbose=False)
        rag._get_llama = _get_llama_gpu

    times, lengths = [], []
    for q in QUESTIONS:
        t0 = time.perf_counter()
        result = rag.answer_question(q, [])
        times.append(time.perf_counter() - t0)
        lengths.append(len(result["answer"].split()))
        print(f"  {times[-1]:6.1f} s  {lengths[-1]:4d} words  {q}", flush=True)
    return {"times_s": times, "answer_words": lengths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        print(json.dumps(run(args.gpu)))
        return

    # Run in a fresh process so the first query is genuinely cold.
    cmd = [sys.executable, __file__, "--child"] + (["--gpu"] if args.gpu else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ)
    sys.stderr.write(proc.stderr[-2000:] if proc.returncode else "")
    lines = proc.stdout.strip().splitlines()
    for line in lines[:-1]:
        print(line)
    data = json.loads(lines[-1])
    t = data["times_s"]
    summary = {
        "model": os.path.basename(os.environ.get("LLAMA_CPP_MODEL", "")),
        "device": "GPU (all layers)" if args.gpu else "CPU only (GSAS-II default)",
        "machine": platform.machine(),
        "processor": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                    capture_output=True, text=True).stdout.strip()
                     or platform.processor(),
        "max_tokens": int(os.environ.get("LLAMA_CPP_MAX_TOKENS", "800")),
        "first_query_s": round(t[0], 1),
        "later_queries_median_s": round(statistics.median(t[1:]), 1),
        "later_queries_range_s": [round(min(t[1:]), 1), round(max(t[1:]), 1)],
        "questions": QUESTIONS,
        **data,
    }
    print(json.dumps({k: v for k, v in summary.items() if k not in ("questions", "times_s", "answer_words")}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
