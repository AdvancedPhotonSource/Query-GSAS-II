"""Latency of the llama-cpp-python backend under different settings.

Goes through the real answer_question() path (retrieval, generation,
citation processing).  The model call is replaced by a streaming call with
the same messages and max_tokens, so that the time until the first token
appears can be recorded as well as the total.

Configurations (each run in a fresh process, CPU and GPU):
  current        production settings (llama-cpp defaults)
  tuned          flash attention on; threads = performance cores
  batch-threads  flash attention on; performance cores used only while
                 reading the prompt, default threads while generating
  batch-threads-noflash  as batch-threads, flash attention off
  tuned+lookup   tuned, plus prompt-lookup decoding (draft tokens are taken
                 from n-grams already in the prompt, then verified by the
                 model; output is the same as without it)

    LLAMA_CPP_MODEL=... python latency_variants.py --out latency_variants_m1max.json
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

from common import HERE  # noqa: F401  (sets GSAS_QUERY_DATA_DIR, sys.path)

QUESTIONS = [
    "How do you set a value of fprime for an atom?",   # Referee 1's query
    "How do I set up a sequential refinement?",
    "How do I refine the background with a Chebyshev polynomial?",
    "What does Mustrain describe and how do I refine it?",
    "How do I export a CIF file after a Rietveld refinement?",
    "How do I calibrate an area detector with a LaB6 standard?",
]


def perf_cores():
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                                  capture_output=True, text=True).stdout)
    except Exception:
        return max(1, (os.cpu_count() or 2) // 2)


def child(config, gpu):
    os.environ["LLM_BACKEND"] = "llama_cpp"
    from functools import lru_cache
    from llama_cpp import Llama
    from gsas_query import rag

    kw = {"n_gpu_layers": -1 if gpu else 0, "verbose": False, "seed": 0}
    if config in ("tuned", "tuned+lookup"):
        n = perf_cores()
        kw.update(flash_attn=True, n_threads=n, n_threads_batch=n)
    if config == "batch-threads":
        # threads = performance cores only for reading the prompt (compute
        # bound); generation (memory bound) keeps llama-cpp's default
        kw.update(flash_attn=True, n_threads_batch=perf_cores())
    if config == "batch-threads-noflash":
        kw.update(n_threads_batch=perf_cores())
    if config == "tuned+lookup":
        from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
        kw["draft_model"] = LlamaPromptLookupDecoding(num_pred_tokens=10)
        kw["logits_all"] = True      # required by llama-cpp-python's draft models

    @lru_cache(maxsize=1)
    def get_llama(model_path, n_ctx):
        return Llama(model_path=model_path, n_ctx=n_ctx, **kw)

    stats = {}

    def answer_streaming(messages, system=rag.SYSTEM_PROMPT, max_tokens=None):
        if max_tokens is None:
            max_tokens = int(os.environ.get("LLAMA_CPP_MAX_TOKENS", "800"))
        llm = get_llama(os.environ["LLAMA_CPP_MODEL"],
                        int(os.environ.get("LLAMA_CPP_N_CTX", "4096")))
        t0 = time.perf_counter()
        first, parts, n = None, [], 0
        for ev in llm.create_chat_completion(
                messages=[{"role": "system", "content": system}] + messages,
                max_tokens=max_tokens, stream=True):
            delta = ev["choices"][0]["delta"].get("content")
            if delta:
                if first is None:
                    first = time.perf_counter()
                parts.append(delta)
                n += 1
        t1 = time.perf_counter()
        stats.update(model_start=t0, first_token=first, end=t1, chunks=n)
        return "".join(parts)

    rag._answer_llama_cpp = answer_streaming
    rows = []
    for q in QUESTIONS:
        stats.clear()
        t0 = time.perf_counter()
        res = rag.answer_question(q, [])
        t_end = time.perf_counter()
        gen_s = stats["end"] - stats["first_token"]
        rows.append({
            "question": q,
            "total_s": round(t_end - t0, 2),
            "first_token_s": round(stats["first_token"] - t0, 2),
            "prompt_s": round(stats["first_token"] - stats["model_start"], 2),
            "generation_s": round(gen_s, 2),
            "tokens": stats["chunks"],
            "tokens_per_s": round(stats["chunks"] / gen_s, 1) if gen_s > 0 else None,
            "answer_words": len(res["answer"].split()),
        })
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    print(json.dumps(rows))


def summarise(rows):
    later = rows[1:]
    med = lambda k: round(statistics.median(r[k] for r in later), 2)
    return {
        "first_query_total_s": rows[0]["total_s"],
        "first_query_first_token_s": rows[0]["first_token_s"],
        "later_total_median_s": med("total_s"),
        "later_first_token_median_s": med("first_token_s"),
        "later_tokens_per_s_median": med("tokens_per_s"),
        "later_answer_words_median": med("answer_words"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "latency_variants_m1max.json"))
    ap.add_argument("--child", nargs=2, metavar=("CONFIG", "DEVICE"), help=argparse.SUPPRESS)
    ap.add_argument("--configs", default="current,tuned,tuned+lookup")
    ap.add_argument("--devices", default="cpu,gpu")
    args = ap.parse_args()
    if args.child:
        child(args.child[0], args.child[1] == "gpu")
        return

    results = {
        "model": os.path.basename(os.environ.get("LLAMA_CPP_MODEL", "")),
        "processor": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                    capture_output=True, text=True).stdout.strip()
                     or platform.processor(),
        "performance_cores": perf_cores(),
        "max_tokens": int(os.environ.get("LLAMA_CPP_MAX_TOKENS", "800")),
        "questions": QUESTIONS,
        "runs": {},
    }
    for device in args.devices.split(","):
        for config in args.configs.split(","):
            name = f"{config} {device}"
            print(f"== {name}", flush=True)
            proc = subprocess.run([sys.executable, __file__, "--child", config, device],
                                  capture_output=True, text=True, env=os.environ)
            if proc.returncode:
                print(proc.stderr[-3000:])
                results["runs"][name] = {"error": proc.stderr[-1000:]}
                continue
            rows = json.loads(proc.stdout.strip().splitlines()[-1])
            results["runs"][name] = {"summary": summarise(rows), "rows": rows}
            print(json.dumps(results["runs"][name]["summary"]), flush=True)
            Path(args.out).write_text(json.dumps(results, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
