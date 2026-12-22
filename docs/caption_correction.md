# Caption correction

Links every figure in a report to its own caption.

Words used here: **raw Docling** is Docling's output without changes. **Dev** is the 35 reports the method was built on, **test** is 15 reports from other companies, kept aside for the final score.

## The problem

Docling turns a PDF into text, tables and pictures, and decides which text is the caption of which picture. Sometimes it takes the wrong text, and more often it finds none. In the test reports, about one figure in five doesn't have the right caption.

An example, a page with two charts, each with its caption just below:

| Chart | Raw Docling | Right caption |
|---|---|---|
| Upper | none | Figure 4-1: Output per Year |
| Lower | Figure 4-2 summarizes the output of ... | Figure 4-2: Output by Site |

The lower chart got a sentence from the text.

## How it works

1. **Find the candidates**: text that starts with "Figure 7-1", "Fig. 3", "Photo 2" or a similar word (Plate, Map, Chart, Graph, Exhibit), text that Docling labelled as a caption, and short headings close to a picture (often a chart's title). Left out are sentences that only mention a figure, notes, captions of tables, and page headers.
2. **Compare.** Every picture is paired with every candidate above or below it. Five numbers (features) describe a pair: how far apart the two are, whether no other candidate is closer to the picture, whether no other picture is closer to the candidate, whether it's on the side where this report usually puts captions, and whether Docling had linked the two.
3. **Score.** A **logistic regression** gives each pair a probability: every feature has a weight, the weighted features are added up, and the sum is turned into a number between 0 and 1. The weights were learned from the dev reports.
4. **Decide.** Each picture takes its most likely candidate, if the probability is at least 0.2. Otherwise it gets no caption. Pictures can share one, such as a row of photos. Under 0.5 the pipeline also prints the page number, so a person can look.

In the example, the sentence isn't a candidate because it only mentions the figure. Both real captions are the nearest ones, on the usual side, so they get a high probability. Only links change. No text is added, removed or rewritten.

## What else was tried

Dev, 2,107 figures. Every report is scored by a model that never saw its company.

| Version | Right | Share | Why it was dropped |
|---|---|---|---|
| **Logistic regression, 5 features** (final) | **2,046** | **97.1 %** | |
| Always the nearest candidate | 2,033 | 96.5 % | more wrong captions: 67 instead of 50 |
| Hand-written rules (the first version) | 2,037 | 96.7 % | only looked half an inch around a picture |
| Logistic regression, 12 features | 2,039 | 96.8 % | more to explain, no gain |
| Random forest, 5 features | 2,044 | 97.0 % | many decision trees that vote: no better, harder to explain |
| Every caption used only once | 2,015 | 95.6 % | rows of photos do share a caption |

They are all close together, and close to the limit: with these candidates, no model can get more than 2,059 right.

## Results on the 15 test reports

| 1,057 figures | Raw Docling | This method |
|---|---|---|
| **Right** (the right caption, or rightly none) | 859 (81.3 %) | **981 (92.8 %)** |
| Wrong caption | 20 | 27 |
| Caption missing | 178 | 47 |
| Caption on a figure that has none | 0 | 2 |

This is the result of the whole pipeline. Without the figure filter in front, the method gets 980. The first version gets 973.

- **It's clearly better than raw Docling**: 125 figures fixed, 3 broken.
- **The gain over the first version isn't a fresh check.** The first version's mistakes on test had shown that its distance limit was too strict. The final version only has a limit for short headings.

## What it still gets wrong, and why

The method's own test run has 77 mistakes:

| Figures | Why |
|---|---|
| 35 | Docling never read the caption, cut it off, or glued two together (25 in one report) |
| 11 | The caption is two lines and the method gives one at most (all in one report) |
| 9 | The caption doesn't start with "Figure N", so it isn't a candidate |
| 7 | Another line near the figure was taken, such as the chart's own title |
| 3 | The figure has no caption, and a heading nearby was taken |
| 12 | Other causes, such as a caption on the next page |

- In 61 of the 77, the right answer isn't among the candidates. Better candidates would help there, a better model wouldn't. Captions that Docling never read are what [the cascade](cascade_improvements.md) can add.
- Short headings as captions worked on dev (32 of 32 right, but 27 of those in one report) and not on test (0 of 11).
- The "not sure" mark finds few of the mistakes: 8 of 77.

## The labels were checked again

The scores are only as good as the labels, so all 3,164 caption labels were compared with the page once more. 54 were wrong and were fixed, 25 on dev and 29 on test. Most were captions that Docling had cut off or misread: the label had pointed at the damaged text, now it holds the text as printed. To see whether the check itself works, 24 mistakes were planted. All 24 were found.

- The model was trained again, and everything on this page was scored again with the new labels. That is why the scores are lower than before (95.1 % on test): the labels are stricter, the method isn't worse.
- Text that is only a part of the right caption, or holds more than it, is now left out of the training. It is neither a right nor a wrong example. On dev this gives the same score as keeping it.
- The new model gives the same 2,107 captions on dev as the old one. Its probabilities are different, and those decide what the cascade is asked.

## Limits

- **English only.** All 50 reports are in English, and so are the words in step 1. "Figure" and "Photo" are the same in French, so captions that start with those would be found. "Carte" or "Planche" wouldn't, unless Docling labels the text as a caption. "Tableau" is only known to [table merging](table_merging.md).
- **Only captions of figures.** Captions of tables aren't corrected or scored.
- It only looks above and below a picture, not beside it, inside it or on another page.

More: [features, commands and code](../src/captioning/README.md), [total scores](../results/README.md).
