# Caption correction

Gives every real figure in a Docling document its caption. Two versions:

- **v2**: a logistic regression says how likely each text block is to be a picture's caption. Accuracy on the 15 test reports: 0.950.
- **v1**: hand-written rules. Test: 0.921 (raw Docling: 0.813). Kept for comparison, described further down.

Both read one DoclingDocument JSON and write a copy where only `pictures[*].captions` and the matching `parent` / `children` links change. No text of Docling's is removed or renumbered. v2 adds captions from the PDF at the end of `texts`, if there is a PDF.

## v2: the model

### Run

From the repo root, in the conda env `docling-cleanup`:

```bash
python -m src.captioning features --split dev      # the pair table -> <data>/features/captions_dev_pairs.csv
python -m src.captioning compare  --split dev      # models, features and cutoffs compared -> results/captions_v2/
python -m src.captioning run      --split dev      # corrected documents -> <data>/05_caption_v2/
python -m src.benchmark captions  --split dev --stage 01_raw_docling --stage 05_caption_v1 --stage 05_caption_v2
```

`run` also takes `--split test`, `--input` (default `01_raw_docling`; the figure filter's output works too) and `--out`. On dev, each company is predicted by a model trained on the other companies. On test, one model trained on all of dev is used. Both save that final model to `models/caption_v2.json` in the repo (`--model` changes it; with another `--data` folder it goes to `<data>/models/`).

The PDFs are read from `<data>/00_source_pdfs/`. A report without one is corrected from Docling's text alone.

From code: `correct(doc, Model.load(path))` in `model.py` returns the corrected copy and one prediction per picture. With a PDF:

```python
found = find_captions(doc, read_pages(pdf_path))  # pdf_text.py
corrected, predictions = correct(found.doc, model, pdf=found)
```

### How it works

1. **Candidates** (`pairs.py`). Text blocks that could be a caption: "Figure N" blocks, blocks Docling labelled `caption`, short headings close to a picture (chart titles) and "(a) ..." panel captions. Never a table's caption, a note, a numbered section heading or a running header / footer. "Table N" only counts for one case: a picture of a table keeps the "Table N" caption Docling gave it. There is no distance limit, except half an inch (36 pt) for short headings. Most of this is v1's candidate finder.
   **From the PDF** (`pdf_text.py`). `pdftotext` gives every line of the PDF with its place. A line that starts with "Figure N", with the lines that go on, is compared with the Docling block at that place:

   | Docling has | Then |
   |---|---|
   | the same text | nothing happens |
   | at least 80 % of the letters ("rigure 9-4") | its block stays, and now counts as a "Figure N" caption |
   | nothing there, a cut-off end, two captions in one block, or nonsense | the PDF's caption becomes a new block and a candidate, Docling's block is no candidate any more |
   | a paragraph, a header, a table caption, a sentence that only mentions the figure | nothing happens |

   A line that Docling has in another block is never a part of the caption. New blocks are ordinary text blocks with an empty `orig`, so the model and the cascade need no special case. At the end, `drop_unused()` takes out those that no picture uses.
2. **Pairs.** Each picture is paired with every candidate above or below it on the page. Furniture pictures and logos in running headers / footers (same place at the page edge on 3 or more pages) are left out, so they get no caption and don't compete for one.
3. **Five features** per pair:

   | Feature | What it says | Weight |
   |---|---|---|
   | `nearest_block` | no other candidate is closer to this picture | +4.1 |
   | `usual_side` | how many of the report's captions on nearby pages are on this side of their picture (-1 none, 1 all) | +3.6 |
   | `nearest_picture` | no other picture is closer to this block | +1.9 |
   | `docling_link` | Docling already linked the two | +1.6 |
   | `distance` | points between them, on a log scale (5 vs 20 matters more than 205 vs 220) | -0.8 |

   Weight = how much the score goes up when the feature goes up by 1 (model trained on all of dev). Pairs whose block holds only a part of the right caption, or more than it (`holds_part`), are left out of the training.
4. **Probability** (`model.py`). Logistic regression adds up the weighted features and turns the sum into a probability from 0 to 1. Examples from the final model:

   | Block | Probability |
   |---|---|
   | 10 pt away, usual side, linked by Docling | 1.00 |
   | 50 pt away, usual side, not linked | 0.96 |
   | caption 250 pt down, with another photo in between | 0.53 |
   | 15 pt away, wrong side, closer to the picture above | 0.00 |

5. **Decision** (`decide()`). The pictures of a page are decided together. A picture takes a block with a probability of at least 0.2, or none, and several pictures can share a block (one caption under a row of photos). Using a "Figure N" block gives a bonus once, so a picture moves to a caption that would be left over instead of sharing its neighbour's. A picture whose best block is a line of its own ("Copper") gets no bonus. The best combination is found with the Hungarian method. The bonus (3) was chosen on dev, where 2 to 4 give nearly the same score.

`caption_v2_predictions.csv`, next to the output, has one row per picture. `decision` is `caption`, `pass_on` (a caption was given, but its probability is under 0.5, so a person or a stronger model should look), `none`, or `not_a_figure`. `pass_on` catches only part of the mistakes: 4 of 39 on dev, 5 of 53 on test.

### Known limits

Counts are pictures v2 gets wrong for that reason, on the 35 dev and 15 test reports. Those without a count for both are from the version before the PDF was read.

- A caption that is printed inside an image can't be found, because the PDF has no letters for it. Together with other captions that Docling didn't read well: 16 dev, 13 test. The [cascade](../cascade/README.md) can read some of them from the page.
- A damaged block stays in the document next to the caption from the PDF, so that text is there twice.
- Only "Figure N" captions are taken from the PDF.
- A caption that doesn't start with "Figure N" often isn't a candidate (5 dev, 9 test).
- Each picture gets one block; only a bare "Figure 8.1" is joined with the block next to it. If the caption is two blocks, such as a figure line and the chart's title, one is missing (1 dev, 11 test, those all in one report).
- A short heading near a picture can be its title or just the next heading. All 32 that v2 used on dev were right (27 in one report), none of the 11 on test.
- The model doesn't look at the words, so a nearer line can win over the right one: a chart's own title or a description under a photo (1 dev, 7 test), or the caption of the figure next to it (8 dev, 2 test).
- A caption can end up under the cutoff, for example on the unusual side of its picture (1 dev, 4 test). `usual_side` counts figure and photo captions together, so photos with the caption below suffer in a report that puts figure captions above.
- Only captions above or below a picture on the same page are considered: not beside it, not inside it (2 test), not on another page (9 dev, 3 test). A figure's own line in a row can lose against the caption of the whole row (3 dev).
- The candidate step relies on the words "Figure", "Photo", ... and on Docling's `caption` label. The five features don't use words (except that `usual_side` is only counted for "Figure N" blocks), but other languages haven't been tested.

Results and what else was tried: [the write-up](../../docs/caption_correction.md).

### Code

- `pdf_text.py`: captions from the PDF. `pairs.py`: candidates, pairs, features. `model.py`: model, training data, decision, `correct()`. `compare.py`: the dev comparison. `__main__.py`: the CLI.
- `assign.py`: v1's rules, and the parts v2 reuses (candidate finder, geometry, `apply_captions`, `tree_problems`).
- Tests: `tests/test_captioning_v2.py` and `tests/test_captioning_pdf.py` (v2), `tests/test_captioning.py` and `tests/test_captioning_spec.py` (v1).

---

## v1: the rules

Re-assigns picture captions in Docling output using layout proximity and "Figure N" patterns. It reads one DoclingDocument JSON per doc and writes a copy with only `pictures[*].captions` changed, plus the tree edits that keep caption blocks' `parent` and `children` in agreement (see below). Text IDs and text content are never changed, and no text blocks are added (no OCR), so the output can be scored by ID with `python -m src.benchmark captions`.

### Run

From the repo root, in the conda env `docling-cleanup`:

```bash
python -m src.captioning rules --split dev
python -m src.benchmark captions --split dev --stage 01_raw_docling --stage 05_caption_v1
```

| Option | Default | |
|---|---|---|
| `--split` | (required) | `dev`, `test` or `all`, from `splits.json` |
| `--input` | `01_raw_docling` | Input stage folder, relative to `--data` or absolute |
| `--out` | `05_caption_v1` | Output folder, relative to `--data` or absolute |
| `--data` | `benchmark_data` | |
| `--splits` | `splits.json` | |
| `--max-gap` | `36` | Max vertical gap between picture and caption, in points |
| `--fallback` | `keep` | Picture with no candidate: `keep` its input caption unless that block is a running header/footer, `keep_all`, or `none` |
| `--identity` | off | Write the input captions back unchanged (round-trip check) |
| `--cross-page` | off | Link a "Figure N" caption that is the last body block of its page to the first picture of the next page (and the mirror case). Hardly changes the score on dev |

Ablation switches, each turns one rule off: `--no-body-filter`, `--no-side-pref`, `--no-sure-first`, `--no-share-groups`, `--no-join`, `--no-table-exclusion`, `--no-short-titles`, `--no-skip-notes`, `--no-note-filter`, `--no-repeat-filter`, `--assignment greedy`.

The summary printed at the end gives the pictures given a caption, the pictures whose captions changed vs the input, and counts per rule.

### Method

1. **Candidates.** A text block is a caption candidate if it starts with a figure pattern (`Figure`, `Fig.`, `Photo`, `Plate`, `Map`, `Chart`, `Graph`, `Exhibit`, then a number like `7`, `7-1`, `8.1`, `A-2`), whatever its label, or if it is labelled `caption`. Short `section_header` blocks (8 words or fewer) are candidates too, but only within 10 pt of a picture: these are chart titles in a grid. A short title can't end in ":" ("Report Prepared for:") or be only stopwords ("and"). Left out:
   - "Table N" blocks and blocks linked to a table in the input;
   - body text that mentions a figure: starts with "In / See / As shown in … Figure N", or the number is followed by `,` `;` `)` or by a lowercase verb such as "shows", "summarizes", "is" ("Figure 4-2 summarizes …");
   - `caption` blocks that are notes ("Source: …", "Notes: …", "A) …", "(…");
   - `caption` blocks whose text (digits aside) appears on 3+ pages: running headers/footers ("Page 151 of 187").
2. **Two-block captions.** A block that is only "FIGURE 8.1" / "Photo 2:" is joined with the block right below it (within 16 pt) or to its right on the same line (within 40 pt). The caption is then both refs, in that order.
3. **Proximity.** A candidate fits a picture if it is on the same page, overlaps it horizontally (at least 30 % of the narrower box) and sits directly above or below it within `--max-gap`. Note/source blocks between the picture and the caption don't count in the gap.
4. **Side preference.** "Figure N" captions that fit only one picture vote for the side (above/below) the document uses, on pages within ±10. If one side has more than twice the votes of the other, a "Figure N" caption on the other side costs 30 pt more.
5. **Assignment.** Sure pairs first ("Figure N", gap ≤ 14 pt, preferred side, fits only this picture). The rest by matching (Hungarian method): as many pairs as possible, then the smallest total cost. Each caption goes to one picture.
6. **Group captions.** Pictures on a page within 24 pt of each other (same row or column) form a group. A caption assigned to one of them that sits right above or below the whole group is shared with the group's pictures that got no caption.
7. **Fallback.** A picture with no candidate keeps its input caption, unless that block is a running header/footer.

**Tree.** `parent` and `children` are kept in agreement:
- a newly linked caption is removed from its old container's `children`, added to the picture's `children`, and gets the picture as `parent`. A caption shared by several pictures is a child of one of them only: the one it was already under, else the first;
- a former caption that is no longer linked is removed from the picture's `children` and inserted into the picture's own parent container right after the picture (so reading order stays near the picture), with that container as `parent`;
- every other block is untouched. `tree_problems()` in `assign.py` lists texts whose parent doesn't list them as a child (or that are listed elsewhere); it finds none on the 35 dev docs, input or output.

### Code

- `assign.py`: patterns, geometry, `Options` (all thresholds and switches), `assign()` (the method), `apply_captions()` (the output writer), `correct()` (both), `tree_problems()` (consistency check).
- `__main__.py`: the CLI (`rules`).
- Tests: `tests/test_captioning.py`.

### Dev results (official)

Scored with the scorer (`python -m src.benchmark captions`) on dev (35 docs, 2,107 scored pictures), with the [checked labels](../../docs/caption_correction.md#the-labels-were-checked-again). Test: 0.921.

Each row: run the method into a folder, then score that folder.

```bash
python -m src.captioning rules --split dev --out /tmp/cap_run [FLAG]
python -m src.benchmark captions --split dev --stage 01_raw_docling --stage /tmp/cap_run
```

| Run | Flag | correct | wrong | missing | extra | correct_none | Acc |
|---|---|---|---|---|---|---|---|
| raw Docling | | 1763 | 61 | 246 | 17 | 20 | 0.846 |
| **v1, full method** | (none) | **2000** | **35** | **35** | **0** | **37** | **0.967** |
| no body-text filter | `--no-body-filter` | 1998 | 37 | 35 | 0 | 37 | 0.966 |
| no side preference | `--no-side-pref` | 1992 | 38 | 40 | 0 | 37 | 0.963 |
| no sure-first step | `--no-sure-first` | 2000 | 35 | 35 | 0 | 37 | 0.967 |
| no shared group captions | `--no-share-groups` | 1970 | 28 | 72 | 0 | 37 | 0.953 |
| no two-block join | `--no-join` | 1993 | 42 | 35 | 0 | 37 | 0.963 |
| fallback: keep every input caption | `--fallback keep_all` | 2000 | 35 | 35 | 17 | 20 | 0.959 |
| fallback: no caption | `--fallback none` | 1985 | 33 | 52 | 0 | 37 | 0.960 |
| no table-caption exclusion | `--no-table-exclusion` | 1996 | 39 | 35 | 0 | 37 | 0.965 |
| no short titles | `--no-short-titles` | 1968 | 49 | 53 | 0 | 37 | 0.952 |
| notes count in the gap | `--no-skip-notes` | 1986 | 34 | 50 | 0 | 37 | 0.960 |
| `caption` notes stay candidates | `--no-note-filter` | 2002 | 33 | 35 | 0 | 37 | 0.968 |
| no header/footer filter | `--no-repeat-filter` | 2000 | 35 | 35 | 17 | 20 | 0.959 |
| greedy instead of matching | `--assignment greedy` | 2000 | 33 | 37 | 0 | 37 | 0.967 |
| cross-page rule on | `--cross-page` | 2001 | 33 | 36 | 0 | 37 | 0.967 |

Notes:
- The body-text filter rejects 121 candidates on dev but gets only 2 more captions right. Sure-first changes nothing: the matching step already picks the same pairs.
- Most of the short-title gain is from one doc (chart titles in a grid), so it may not carry over to test.
- Remaining errors (full method, 70): 32 captions that Docling never read, cut off or merged. The others are mostly panels with a line of their own, captions on another page, and captions more than 36 pt away.
