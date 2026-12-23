# Answer review (Section 3.3 of the paper)

- `make_answers.py` draws 20 of the 40 evaluation questions
  (`../questions_v042.json`) with `random.Random(20261220).sample`, before any
  answer is generated, adds the Figure 2 question as item 21, and asks each
  question once in a new Python process (version 0.4.4, Llama 3.2 3B
  Q4_K_M, index of 17 December 2026). Output: `answers.json`, with each
  answer, its sources and the passages the model was given.
- `make_sheet.py` builds the reviewer's Word document and rating sheet from
  `answers.json`.
- `ratings_brian_raw.tsv` holds B. H. Toby's ratings and comments as
  received (23 December 2026). Each answer was read in full and rated as a
  whole; individual citations were not checked.

Rating labels: the sheet offered OK / Needs improvement / Wrong. Items 1
and 2 were marked "With corrections" (a label from an earlier draft of the
sheet) and are counted as "Needs improvement". Counts for items 1-20:
OK 7, Needs improvement 12, Wrong 1. Item 21 (the Figure 2 question) was
rated OK and is reported separately.

The reviewer's summary, from his covering note: most answers have problems,
many due to documentation being unclear, or to the answer assuming an
interface in which a command opens a dialog for input, whereas GSAS-II
often works by selecting a data-tree item, which changes the window; most
answers would nonetheless help a user find content related to the question.
