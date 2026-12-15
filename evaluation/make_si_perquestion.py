"""Write the rows of the SI per-question table from an evaluation results
file (output of eval_production_nomic.py), so that no number in the table is
typed by hand.

    python evaluation/make_si_perquestion.py eval_results_v042.json > si_perquestion_v042.tex
"""
import json
import sys
from pathlib import Path

PREFIXES = [
    ("https://advancedphotonsource.github.io/GSAS-II-tutorials/", "tut/"),
    ("https://briantoby.github.io/PowderCrystallography/", "book/"),
    ("https://gsas-ii.readthedocs.io/en/latest/", "rtd/"),
]
MAX_URL = 45


def short(url):
    for long, abbr in PREFIXES:
        if url.startswith(long):
            url = abbr + url[len(long):]
            break
    if len(url) > MAX_URL:                       # keep the directory only
        head = url.rsplit("/", 1)[0] + "/"
        url = head if len(head) < len(url) else url
    return url.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("#", "\\#").replace("%", "\\%")


def main():
    path = Path(sys.argv[1])
    if not path.is_absolute():
        path = Path(__file__).parent / path
    data = json.loads(path.read_text())
    last = None
    yn = lambda b: "Y" if b else "N"
    for q in data["per_question"]:
        if q["category"] != last:
            print(f"  % ── {q['category']} ──")
            last = q["category"]
        print(f"  {q['id']:>2} & {q['category']:<11} & {yn(q['h1'])} & {yn(q['h3'])} & "
              f"{yn(q['h6'])} & {q['rr']:.2f} & {short(q['top_url'] or '')} \\\\")


if __name__ == "__main__":
    main()
