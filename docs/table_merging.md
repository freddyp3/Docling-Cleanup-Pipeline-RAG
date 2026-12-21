# Table merging

Puts tables back together that were cut at a page break.

Words used here: **raw Docling** is Docling's output without changes. **Dev** is the 35 reports the method was built on, **test** is 15 reports from other companies, kept aside for the final score.

## The problem

Docling reads one page at a time. A table that runs over three pages comes out as three tables, and usually only the first one has the title. In the test reports, 213 tables are cut like this.

An example, with made-up numbers:

```
page 84    Table 9-2: Cost Estimate
           Description        Growth ($M)   Sustaining ($M)   Total ($M)
           Equipment          12.0          80.0              92.0         ... and 5 more rows

page 85    (no title)
           Description        Growth ($M)   Sustaining ($M)   Total ($M)
           Training           1.5           0.5               2.0
           Total              31.0          104.0             135.0
```

Someone who finds the second table can't tell what it's the total of. After merging, it's one table with one title.

## How it works

1. **Find the pairs**: a table that ends on one page, and the next table, if that starts on the following page. Tables of contents are skipped (Docling has its own label for them).
2. **Describe each pair** with 13 numbers (features), in four groups:
   - *Titles*: do both have the same table number, different ones, or does only the second have one?
   - *Shape*: the same words in the header, as many columns, the same left and right edges? Is one empty?
   - *In between*: a heading, a paragraph, how many other items?
   - *Place on the page*: how much space is left below the first table and above the second?
3. **Score.** A **logistic regression** turns them into the probability that it's one table: every feature has a weight, the weighted features are added up, and the sum is turned into a number between 0 and 1. The weights were learned from the dev reports.
4. **Decide.** From 0.5 up, the two are joined. Below that they stay apart. Between 0.3 and 0.5 the pipeline also prints the page number, so a person can look.
5. **Join.** The rows go under each other, and a repeated header is dropped. The text in the cells doesn't change. Longer tables are joined pair by pair.

In the example, the headers, columns and edges are the same and nothing is in between. So the probability is high.

## What else was tried

Mistakes are wrong joins plus missed joins. On dev, every report is scored by a model that never saw its company.

| Version | Mistakes, dev | Mistakes, test | Why it was dropped |
|---|---|---|---|
| **Logistic regression, 13 features** (final) | **24** | **9** | |
| A 4-line rule: join, unless the second table has its own number, or a heading or a paragraph is in between | 17 | 10 | about as good, but can't say when it isn't sure |
| Also using the list of tables at the front of the report | 19 | 12 | a language model has to read it in every report, and it hardly helps |
| That list as a fixed rule | 38 | not run | the lists have mistakes themselves |
| Stricter settings against wrong joins | 24 to 27 | not run | misses more joins |

## Results on the 15 test reports

| 1,116 pairs | Raw Docling | This method |
|---|---|---|
| **Cut tables put back together exactly** (of 213) | 0 | **211** |
| Joins found (of 739) | 0 | 738 |
| Separate tables joined by mistake (of 377 pairs) | 0 | 8 (2.1 %) |
| F1 (one score from 0 to 1 for wrong and missed joins) | 0 | 0.994 |

These scores make the task look easier than it is:

- **Most pairs are easy.** 93 % of the test pairs were labelled automatically, when a fixed rule and an AI suggestion agreed. That rule looks at much the same things as the model, so a high score on these proves little. (The labels themselves look fine: 80 random pairs were labelled again by AI that couldn't see the first label, and all 80 matched.)
- **On the hard pairs it's right 90 % of the time.** Those are the 77 that were labelled by hand. On dev it's 82 % of 124.
- **The 4-line rule does about as well.** What the model adds is a probability, so unsure pairs can be reported.
- **Test was run twice**, with the list of tables and without. The list was dropped for its cost, but both scores were known by then.

## What it still gets wrong, and why

A wrong join is worse than a missed one: rows end up under another table's title and nobody notices, while a missed join leaves things as they are today. The mistakes on dev were checked one by one:

- **12 wrong joins.** Eight are lab certificates in one report. One page lists the elements Al, As, B ... for a set of samples, the next one Fe, Ga, Ge ... for the same samples. Same layout, no title, nothing in between. Two more are similar certificates, two are one-offs.
- **12 missed joins.** Seven are in that same report, where Docling left 69 to 124 loose bits of text between the pieces. Three are in the only dev report that repeats the table number on the next page, so the model that scored it had never seen that. Two are one-offs.
- **Values under the wrong header.** On some pages Docling reads two columns as one. In one report that happened to "Year" and "Company", so every later value on that page sits one column too far left. This isn't repaired, but the pipeline prints the pages of tables whose pieces have different column counts (31 of the 216 joined data tables on test).

On test, the 8 wrong joins are in two reports and the missed one is in a third. No test report has such certificates, which is the main reason that test scores higher than dev.

## Limits

- A table that continues in the next text column of the same page isn't handled. There are no labelled examples of that.
- A repeated header that Docling didn't mark as one stays in the middle of the table (12 of 650 joined pieces on dev).
- Only data tables are scored, and only whether they're joined, not what's in the cells. The pipeline also joins lists of abbreviations: 60 more joins on dev, and by eye 58 of them are right.

More: [features, commands and code](../src/merging/README.md), [total scores](../results/README.md).
