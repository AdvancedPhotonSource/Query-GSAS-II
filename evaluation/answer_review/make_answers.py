"""Generate the answers for the manual answer review.

Twenty of the 40 evaluation questions (evaluation/questions_v042.json) are
drawn with random.Random(SEED).sample, without looking at the answers.  The
question shown in Figure 2 of the paper is added as a separate item; it is
reviewed but not counted in the 20.

Each question is asked in a new Python process, so that every answer is the
first question of a fresh session (no conversation history), as when a user
opens the assistant in GSAS-II.

    LLM_BACKEND=llama_cpp LLAMA_CPP_MODEL=.../Llama-3.2-3B-Instruct-Q4_K_M.gguf \
    GSAS_QUERY_DATA_DIR=~/.GSASII/query_gsas2_v044 \
    python evaluation/answer_review/make_answers.py
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
QUESTIONS = HERE.parent / "questions_v042.json"
OUT = HERE / "answers.json"
SEED = 20261220
N = 20
FIGURE_QUESTION = ("What is the Debye diffuse scattering equation and how do I "
                   "use it for background fitting?")

ONE = r'''
import json, sys, time
import gsas_query
from gsas_query import rag
q = sys.argv[1]
seen = {}
_retrieve = rag._retrieve
def keep(text):
    # Record the passages the model is given, so the reviewer can compare
    # each cited passage with the statement it is attached to.
    context, sources, citations, chunk_texts = _retrieve(text)
    for k, c in citations.items():
        seen[(c["url"], c["section"])] = chunk_texts[int(k) - 1]
    return context, sources, citations, chunk_texts
rag._retrieve = keep
t = time.time()
r = rag.answer_question(q, [])
cites = {k: dict(c, passage=seen.get((c["url"], c["section"]), ""))
         for k, c in r.get("citations", {}).items()}
print(json.dumps({"answer": r["answer"], "sources": r["sources"],
                  "citations": cites, "backend": r["backend"],
                  "seconds": round(time.time() - t, 1),
                  "version": gsas_query.__version__}))
'''


def main():
    qs = json.loads(QUESTIONS.read_text())["questions"]
    ids = sorted(random.Random(SEED).sample([q["id"] for q in qs], N))
    items = [dict(q, item=i + 1) for i, q in enumerate(q for q in qs if q["id"] in ids)]
    items.append({"item": N + 1, "id": None, "category": "Figure 2",
                  "question": FIGURE_QUESTION, "ground_truth_urls": []})
    env = dict(os.environ)
    for k in ("LLM_BACKEND", "LLAMA_CPP_MODEL", "GSAS_QUERY_DATA_DIR"):
        if not env.get(k):
            sys.exit(f"{k} is not set")
    out = {"seed": SEED, "model": Path(env["LLAMA_CPP_MODEL"]).name,
           "index": Path(env["GSAS_QUERY_DATA_DIR"]).name, "items": []}
    for it in items:
        p = subprocess.run([sys.executable, "-c", ONE, it["question"]], env=env,
                           capture_output=True, text=True, cwd=HERE.parent.parent)
        if p.returncode:
            sys.exit(p.stderr[-2000:])
        r = json.loads(p.stdout.strip().splitlines()[-1])
        out["version"] = r.pop("version")
        out["items"].append(dict(it, **r))
        print(f"{it['item']:2d} Q{it['id']} {r['seconds']:5.1f}s {it['question'][:60]}", flush=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
