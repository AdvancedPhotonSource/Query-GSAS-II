"""Build the reviewer documents from answers.json.

    python evaluation/answer_review/make_sheet.py

writes
  answer_review.docx  one page per question: the answer as the user sees it,
                      its sources with links, and a place for the rating;
  ratings.xlsx        the same ratings as a table (one row per answer).

The reviewer reads each whole answer and rates it OK / Needs improvement /
Wrong, with an optional comment.
"""
import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).parent
DATA = json.loads((HERE / "answers.json").read_text())
RATINGS = ["OK", "Needs improvement", "Wrong"]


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
    "Please read each answer in full and rate it as a whole:",
    "  OK - correct, and a user could follow it.",
    "  Needs improvement - mostly right, but with a mistake, a gap or a misleading step.",
    "  Wrong - a user following it would be misled.",
    "A short comment is welcome for anything other than OK (for example, which step is wrong).",
    "Each question was asked once, in a new session, as a user would ask it in GSAS-II; the "
    "answers are unedited. Items 1-20 are 20 of the paper's 40 evaluation questions, drawn at "
    f"random (seed {DATA['seed']}) before any answer was generated. Item 21 is the Figure 2 "
    "question, rated separately.",
    "Type your rating under each answer in this document, or in ratings.xlsx, whichever is easier.",
]


def build_docx():
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    doc.add_heading("Query-GSAS-II answer review", 0)
    doc.add_paragraph(f"Query-GSAS-II {DATA['version']}, Llama 3.2 3B ({DATA['model']}), "
                      f"documentation index of 17 December 2026.")
    for s in INSTRUCTIONS:
        doc.add_paragraph(s.strip(), style="List Bullet 2" if s.startswith("  ") else "List Bullet")
    for it in DATA["items"]:
        doc.add_page_break()
        tag = f"Q{it['id']}, {it['category']}" if it["id"] else "Figure 2 question, rated separately"
        doc.add_heading(f"Item {it['item']} ({tag})", 1)
        p = doc.add_paragraph(); p.add_run(it["question"]).bold = True
        for line in it["answer"].splitlines():
            if line.strip():
                doc.add_paragraph(line.strip()).paragraph_format.space_after = Pt(2)
        p = doc.add_paragraph(); r = p.add_run("Sources"); r.bold = True; r.font.size = Pt(9)
        for k in sorted(it["citations"], key=int):
            c = it["citations"][k]
            p = doc.add_paragraph()
            r = p.add_run(f"[{k}] {c['title']} › {c['section']}   "); r.font.size = Pt(9)
            add_link(p, c["url"], "open")
            p.paragraph_format.space_after = Pt(0)
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(10)
        r = p.add_run("Rating (OK / Needs improvement / Wrong):  "); r.bold = True
        r.font.color.rgb = RGBColor(0x1A, 0x4F, 0x8A)
        p = doc.add_paragraph(); r = p.add_run("Comment:  "); r.bold = True
        r.font.color.rgb = RGBColor(0x1A, 0x4F, 0x8A)
    doc.save(HERE / "answer_review.docx")


def build_xlsx():
    wb = Workbook()
    ws = wb.active; ws.title = "Ratings"
    head = Font(bold=True, color="FFFFFF"); fill = PatternFill("solid", fgColor="1A4F8A")
    wrap = Alignment(wrap_text=True, vertical="top")
    cols = [("Item", 6), ("Question ID", 10), ("Question", 70), ("Rating", 20), ("Comment", 70)]
    ws.append([c for c, _ in cols])
    for i, (_, w) in enumerate(cols, 1):
        cell = ws.cell(1, i); cell.font = head; cell.fill = fill; cell.alignment = wrap
        ws.column_dimensions[cell.column_letter].width = w
    for it in DATA["items"]:
        ws.append([it["item"], it["id"] or "Fig. 2", it["question"], "", ""])
        for c in range(1, 6):
            ws.cell(ws.max_row, c).alignment = wrap
    dv = DataValidation(type="list", formula1='"' + ",".join(RATINGS) + '"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"D2:D{ws.max_row}")
    ws.freeze_panes = "D2"
    wb.save(HERE / "ratings.xlsx")


if __name__ == "__main__":
    build_docx()
    build_xlsx()
    print(f"{len(DATA['items'])} answers")
