"""
End-to-end latency of the Ollama backend (llama3:8b), on the GPU (Ollama default)
or CPU only, through the real answer_question() path. The first query includes
loading the model (any resident copy is unloaded first).

    python evaluation/latency_ollama.py gpu|cpu
"""
import sys, time, statistics, json, httpx
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))
import os
os.environ["LLM_BACKEND"] = "ollama"; os.environ["OLLAMA_MODEL"] = "llama3:latest"
from gsas_query import rag
cpu = sys.argv[1] == "cpu"
orig_post = httpx.post
def post(url, json=None, **kw):
    if cpu and json is not None and "messages" in json:
        json = dict(json); json["options"] = dict(json.get("options") or {}, num_gpu=0)
    return orig_post(url, json=json, **kw)
httpx.post = post
# unload any resident copy so the first query includes model loading
orig_post("http://localhost:11434/api/generate", json={"model": "llama3:latest", "keep_alive": 0}, timeout=60)
QS = ["How do you set a value of fprime for an atom?", "How do I set up a sequential refinement?",
      "How do I refine the background with a Chebyshev polynomial?", "What does Mustrain describe and how do I refine it?",
      "How do I export a CIF file after a Rietveld refinement?", "How do I calibrate an area detector with a LaB6 standard?"]
ts = []
for q in QS:
    t = time.perf_counter(); r = rag.answer_question(q, []); ts.append(time.perf_counter() - t)
    print(f"  {ts[-1]:6.1f} s {len(r['answer'].split()):4d} words  {q}", flush=True)
res = {"model": "llama3:8b (Ollama, Q4_0)", "device": "CPU only" if cpu else "GPU (Ollama default)",
       "processor": "Apple M1 Max", "first_query_s": round(ts[0], 1),
       "later_queries_median_s": round(statistics.median(ts[1:]), 1),
       "later_queries_range_s": [round(min(ts[1:]), 1), round(max(ts[1:]), 1)], "times_s": ts, "questions": QS}
print(json.dumps({k: v for k, v in res.items() if k not in ("times_s", "questions")}))
open(f"evaluation/latency_ollama_llama3_8b_{sys.argv[1]}_m1max.json", "w").write(json.dumps(res, indent=2))
