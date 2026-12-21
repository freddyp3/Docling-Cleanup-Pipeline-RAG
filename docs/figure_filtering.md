# Figure filtering

Removes the pictures in a report that aren't figures, such as logos and signatures.

Words used here: **raw Docling** is Docling's output without changes. **Dev** is the 35 reports the method was built on, **test** is 15 reports from other companies, kept aside for the final score.

## The problem

Docling turns a PDF into text, tables and pictures. It keeps every picture it finds, also the ones that aren't figures: company logos in page headers, signatures and seals, lines, cover art. We call those **furniture**. In the 50 reports, three out of four pictures are furniture (9,236 of 12,400).

A typical page has three pictures: two logos in the page header and a captioned photo. Docling keeps all three. Only the photo should stay.

## How it works

1. **Describe every picture with numbers** (features): where it is, how big, how far into the report, on how many other pages the same image or the same spot is used, whether it has a caption, and whether a professional title such as "P.Geo." is next to it. Some features combine others, such as "on the first or last page, *and* wide, *and* nothing in that spot on other pages".
2. **Ask four small models**, one per kind of furniture: header or footer, logo, signature or seal, decorative. Each is a **logistic regression**: every feature has a weight, the weighted features are added up, and the sum is turned into a probability between 0 and 1. The weights were learned from the dev reports.
3. **Decide.** The kind with the highest probability wins. The picture is removed if that probability reaches the cutoff of its kind: 0.8 for logos, 0.5 for signatures, 0.3 for the other two. If two kinds are close, both have to reach their cutoff. Otherwise it stays. If it stays although one kind got 0.5 or more, the pipeline prints the page number, so a person can look.

The cutoff for logos is high on purpose: a logo that stays is clutter, but a figure that's removed is lost. "Removed" means marked as page furniture. The picture stays in the file, but not in the text made from it.

## What else was tried

Dev, 6,573 pictures. Every report is scored by models that never saw its company.

| Version | Figures removed by mistake | Furniture left in | Why it was dropped |
|---|---|---|---|
| **Final version** | **1** | **7** | |
| Logo cutoff 0.5 (the first version) | 9 | 1 | loses more figures |
| One cutoff, 0.8, for all four kinds | 1 | 57 | saves no figure |
| No combined features | 431 | 31 | adding up can't say "A *and* B" |
| Logos without "how far into the report" | 5 | 30 | this feature causes mistakes (see below), but fewer than it prevents |

More features for decorative pictures (colour, shape, caption) didn't help.

## Results on the 15 test reports

| 5,827 pictures | Raw Docling | This method |
|---|---|---|
| **Real figures removed by mistake** (of 1,057) | 0 | **6 (0.6 %)** |
| Furniture left in (of 4,770) | 4,770 | 13 |
| F1 (one score from 0 to 1 for both kinds of mistake) | 0 | 0.998 |
| Headers and footers removed (of 4,698) | 0 % | 99.8 % |
| Logos removed (of 40) | 0 % | 100 % |
| Signatures and seals removed (of 16) | 0 % | 100 % |
| Decorative pictures removed (of 16) | 0 % | 75 % |

- **Most of it is easy.** 98 % of the furniture is headers and footers.
- **This was a second look at test.** With the first logo cutoff (0.5), 16 figures were removed and 2 pieces of furniture left in. The new cutoff was chosen on dev, but by then the test mistakes were known.

## What it still gets wrong, and why

- **It removes 6 real figures.** Four are in a supplier's brochure at the back of one report. Three of those were taken for logos: from 12 logos on lab certificates in two dev reports, the model learned that pictures late in a report are more often logos. The fourth one and a cover photo were taken for decoration: that model has in effect learned one rule, "wide, on the first or last page", and doesn't look at the image. The last one is a grey patch from a map's legend. The labels of the brochure and the cover photo are debatable. With other labels the count would be 1 or 8.
- **It leaves 13 pieces of furniture in.** Nine are headers or footers with a small company logo. The first version still removed those: they are the price of the higher logo cutoff.
- **It often names the wrong kind.** 125 of the 164 pictures it calls a logo are something else. Except for 3 of the real figures above, they are other furniture, mostly headers, so removing them was still right.

## Limits

- It needs the pictures inside Docling's JSON (`generate_picture_images=True`). Without them it leaves more furniture in: 73 pieces on dev instead of 7.
- Some kinds are rare: it learned from only 8 decorative pictures and 23 signatures and seals.
- It doesn't understand what a picture shows, and it was only tested on one kind of document: long technical reports in English.

More: [features, commands and code](../src/filtering/README.md), [total scores](../results/README.md).
