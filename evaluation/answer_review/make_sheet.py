"""Build the reviewer documents from answers.json.

    python evaluation/answer_review/make_sheet.py

writes
  answer_review.docx  one section per question: the answer with numbered
                      lines, and each cited source with a link and the exact
                      passage the model was given;
  scoring.xlsx        one row per answer line, to be filled in by each
                      reviewer in a copy of their own (scoring_<name>.xlsx).

The lines are those of the answer as shown to the user; citation markers
are attached per line by the post-processor, so a line is the unit at which
a citation can be checked.
"""
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).parent
DATA = json.loads((HERE / "answers.json").read_text())
CITE = re.compile(r"\[(\d+)\]")

CORRECT = ["Yes", "Partly", "No", "Can't tell", "n/a"]
SUPPORT = ["Yes", "Partly", "No", "No citation"]
USABLE = ["Yes", "With corrections", "No"]


def lines_of(answer):
    return [l.strip() for l in answer.splitlines() if l.strip()]


def add_link(paragraph, url, text):
    """Insert a clickable hyperlink run into a python-docx paragraph."""
    part = paragraph.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                         is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color"); color.set(qn("w:val"), "0055CC"); rpr.append(color)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    run.append(rpr)
    t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


INSTRUCTIONS = [
    "Each question was asked once, in a fresh session, as a user would ask it in GSAS-II. "
    "The answers have not been edited or selected.",
    "Items 1-20 are the review sample: 20 of the 40 evaluation questions, drawn at random "
    f"(seed {DATA['seed']}) before any answer was generated. Item 21 is the question shown "
    "in Figure 2 of the paper; please review it too, but it is reported separately.",
    "For every numbered line of an answer, record in scoring.xlsx (your own copy):",
    "  Correct? - is what the line says true for GSAS-II? Yes / Partly (part of it is wrong "
    "or misleading) / No / Can't tell / n/a (headings or lines with no claim).",
    "  Cited passage supports it? - open the passage printed under the cited number (and the "
    "page, if needed). Yes / Partly / No / No citation.",
    "The citation numbers in an answer refer to the numbered sources under it (the Sources "
    "panel in GSAS-II). If the model wrote its own reference list at the end of an answer, "
    "its numbering may not match; score those lines like any others.",
    "Judge the line as written, not what the model probably meant. Use Notes for anything "
    "important, e.g. an invented menu item or a wrong value.",
    "On the Answers sheet, say whether the answer as a whole would let a user do what they "
    "asked (Yes / With corrections / No), and note anything important it leaves out.",
]


def build_docx():
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    doc.add_heading("Query-GSAS-II answer review", 0)
    meta = (f"Query-GSAS-II {DATA['version']}, {DATA['model']}, "
            f"index {DATA['index']} (5,868 passages), llama-cpp backend.")
    doc.add_paragraph(meta)
    for s in INSTRUCTIONS:
        doc.add_paragraph(s, style="List Bullet" if not s.startswith("  ") else "List Bullet 2")
    for it in DATA["items"]:
        doc.add_page_break()
        tag = f"Q{it['id']}, {it['category']}" if it["id"] else "Figure 2 question (not counted)"
        doc.add_heading(f"Item {it['item']} ({tag})", 1)
        p = doc.add_paragraph(); r = p.add_run(it["question"]); r.bold = True
        doc.add_heading("Answer", 2)
        for n, line in enumerate(lines_of(it["answer"]), 1):
            p = doc.add_paragraph()
            r = p.add_run(f"L{n}  "); r.bold = True; r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
            p.add_run(line)
            p.paragraph_format.space_after = Pt(2)
        doc.add_heading("Sources: the passages the model was given, numbered as in the answer", 2)
        for k in sorted(it["citations"], key=int):
            c = it["citations"][k]
            p = doc.add_paragraph()
            r = p.add_run(f"[{k}] {c['title']} › {c['section']}   "); r.bold = True
            add_link(p, c["url"], "open page")
            q = doc.add_paragraph(c.get("passage", "").strip())
            for run in q.runs:
                run.font.size = Pt(8.5); run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            q.paragraph_format.left_indent = Pt(18)
    doc.save(HERE / "answer_review.docx")


def build_xlsx():
    wb = Workbook()
    ws = wb.active; ws.title = "Instructions"
    ws.column_dimensions["A"].width = 120
    ws.append(["Reviewer name:"]); ws["A1"].font = Font(bold=True)
    ws.append([""])
    for s in INSTRUCTIONS:
        ws.append([s]); ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=True)

    head = Font(bold=True, color="FFFFFF"); fill = PatternFill("solid", fgColor="1A4F8A")
    wrap = Alignment(wrap_text=True, vertical="top")

    li = wb.create_sheet("Lines")
    cols = [("Item", 6), ("Question ID", 10), ("Line", 6), ("Text", 80), ("Citations", 10),
            ("Correct?", 12), ("Cited passage supports it?", 16), ("Notes", 40)]
    li.append([c for c, _ in cols])
    for i, (_, w) in enumerate(cols, 1):
        li.column_dimensions[li.cell(1, i).column_letter].width = w
        li.cell(1, i).font = head; li.cell(1, i).fill = fill; li.cell(1, i).alignment = wrap
    for it in DATA["items"]:
        for n, line in enumerate(lines_of(it["answer"]), 1):
            cites = ", ".join(sorted(set(CITE.findall(line)), key=int))
            li.append([it["item"], it["id"] or "Fig. 2", f"L{n}", line, cites,
                       "", "" if cites else "No citation", ""])
            for c in range(1, 9):
                li.cell(li.max_row, c).alignment = wrap
    li.freeze_panes = "D2"
    end = li.max_row
    dv1 = DataValidation(type="list", formula1='"' + ",".join(CORRECT) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"' + ",".join(SUPPORT) + '"', allow_blank=True)
    li.add_data_validation(dv1); li.add_data_validation(dv2)
    dv1.add(f"F2:F{end}"); dv2.add(f"G2:G{end}")

    an = wb.create_sheet("Answers")
    cols = [("Item", 6), ("Question ID", 10), ("Category", 12), ("Question", 60),
            ("Answer usable?", 16), ("Important omissions or errors", 60)]
    an.append([c for c, _ in cols])
    for i, (_, w) in enumerate(cols, 1):
        an.column_dimensions[an.cell(1, i).column_letter].width = w
        an.cell(1, i).font = head; an.cell(1, i).fill = fill; an.cell(1, i).alignment = wrap
    for it in DATA["items"]:
        an.append([it["item"], it["id"] or "Fig. 2", it["category"], it["question"], "", ""])
        for c in range(1, 7):
            an.cell(an.max_row, c).alignment = wrap
    dv3 = DataValidation(type="list", formula1='"' + ",".join(USABLE) + '"', allow_blank=True)
    an.add_data_validation(dv3); dv3.add(f"E2:E{an.max_row}")
    an.freeze_panes = "E2"
    wb.save(HERE / "scoring.xlsx")
    return end - 1


if __name__ == "__main__":
    build_docx()
    n = build_xlsx()
    print(f"{len(DATA['items'])} answers, {n} lines")
