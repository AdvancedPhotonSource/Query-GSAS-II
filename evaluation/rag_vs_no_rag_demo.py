"""
Qualitative RAG-vs-no-RAG comparison on GSAS-II-specific questions designed
to expose where a general-purpose LLM (no retrieval) hallucinates exact
menu paths, API method names, or version-specific details that an LLM's
training data would not reliably contain.

Uses the real production system (gsas_query.rag.answer_question) for the
RAG condition, and a bare Ollama call with no retrieved context for the
no-RAG baseline, both on the same backend model for a fair comparison.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ["LLM_BACKEND"] = "ollama"
os.environ["OLLAMA_MODEL"] = "llama3:latest"

from gsas_query.rag import answer_question, SYSTEM_PROMPT

QUESTIONS = [
    {
        "id": "H1",
        "q": "What is the exact GSASIIscriptable method to retrieve the Rwp "
             "and lattice parameters from the most recently completed "
             "refinement, without re-running it?",
    },
    {
        "id": "H2",
        "q": "In a GSAS-II script, what object type does G2Project.histogram() "
             "return, and what method on it gives the background-subtracted "
             "intensities?",
    },
    {
        "id": "H3",
        "q": "What is the exact GUI menu path to switch a powder histogram's "
             "profile function from the default pseudo-Voigt to one of the "
             "alternative peak-shape models?",
    },
    {
        "id": "H4",
        "q": "Where in the GSAS-II GUI do you set a fixed background using "
             "manually-picked points, as opposed to a polynomial background "
             "function?",
    },
    {
        "id": "H5",
        "q": "What is GSAS-II's internal parameter name for the Lorentzian "
             "isotropic microstrain broadening term, as it would appear in a "
             "constraint expression?",
    },
    {
        "id": "H6",
        "q": "As of the current GSAS-II release, can get_LastFitResults() be "
             "called before any refinement has been run in the session, and "
             "what happens if you try?",
    },
    {
        "id": "H7",
        "q": "Does GSAS-II support anisotropic peak broadening via spherical "
             "harmonics, and if so, under what tab/dialog is it configured?",
    },
    {
        "id": "H8",
        "q": "What GSAS-II tutorial demonstrates combined X-ray and neutron "
             "(CW/TOF) joint refinement, and what is unique about how shared "
             "phase parameters are linked between the two histograms?",
    },
]


def bare_llm_answer(question: str) -> str:
    """No-RAG baseline: same model, same system prompt, but no retrieved context."""
    payload = json.dumps({
        "model": "llama3:latest",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    return data["message"]["content"]


def main():
    results = []
    for item in QUESTIONS:
        print(f"\n{'='*70}\n{item['id']}: {item['q']}\n{'='*70}")

        rag_result = answer_question(item["q"], [])
        print(f"\n--- RAG answer (backend={rag_result['backend']}) ---")
        print(rag_result["answer"])
        print("\nSources used:")
        for s in rag_result["sources"][:3]:
            print("  -", s["url"])

        no_rag = bare_llm_answer(item["q"])
        print(f"\n--- No-RAG baseline (bare llama3:latest, no retrieval) ---")
        print(no_rag)

        results.append({
            "id": item["id"], "question": item["q"],
            "rag_answer": rag_result["answer"],
            "rag_sources": [c["url"] for c in rag_result["citations"].values()],
            "no_rag_answer": no_rag,
        })

    out = Path(__file__).parent / "rag_vs_no_rag_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nSaved full results to {out}")


if __name__ == "__main__":
    main()
