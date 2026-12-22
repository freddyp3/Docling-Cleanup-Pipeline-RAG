# Improving the cascade

How the second opinion for unsure cases went from almost no effect to 41 % fewer mistakes, and what didn't work.

Words used here: **dev** is the 35 reports the pipeline was built on. Every report is scored by models that never saw its company. **Claude** was simulated for these numbers, see [How it was measured](#how-it-was-measured).

## Result

Mistakes on dev, out of 2,107 real figures, 4,466 pieces of furniture (logos, headers and so on) and 1,086 pairs of tables:

| | Logistic regression alone | First cascade | Better questions | Reading missed captions (final) |
|---|---|---|---|---|
| Furniture left in | 7 | 3 | 1 | **1** |
| Real figures removed | 1 | 1 | 1 | 1 |
| Captions wrong, missing or too many | 58 | 58 | 49 | **35** |
| Tables joined wrongly, or not joined | 24 | 24 | 16 | **16** |
| **Total** | **90** | **86** | **67** | **53** |

Caption accuracy went from 97.2 % to 98.3 %, table merging F1 from 0.980 to 0.986, and 229 instead of 224 of the 241 cut tables are put back together exactly. That costs 187 questions: 5 per report on average.

## Where it started

Each step is a logistic regression that marks some cases as unsure. The first cascade asked a small local vision model (Qwen2.5-VL 3B) about those, and Claude only if the local model wasn't sure either. The local model changed no score at all, and Claude on top of it fixed 4 mistakes. Three causes:

1. **The right answer wasn't offered.** 22 of the 43 unsure captions were wrong, and in 16 of them the true caption wasn't among the choices.
2. **Most mistakes weren't marked as unsure.** Only 65 cases were asked. Many mistakes had a probability a bit outside that zone.
3. **The local model was sure and wrong,** so Claude was never asked.

## What changed

**Better caption questions.** The model now also gets nearby text that the logistic regression skips, figure captions from the pages before and after, and the places of the other figures. Together with the wider zone below, the mistakes that an answer could fix went from 7 to 20.

**Wider zones, where they pay off.** All zones were compared with the same answers:

| Step | Asked when the probability is | Mistakes fixed | New mistakes |
|---|---|---|---|
| Captions | 0.2 to 0.5 (as before) | 1 | 0 |
| | below 0.8 | 12 | 19 |
| | **0.1 to 0.8** | **10** | **1** |
| Tables | 0.3 to 0.5 (as before) | 2 | 0 |
| | **0.2 to 0.9** | **8** | **0** |

Asking about every unlikely caption made things worse: when a figure has no caption, the model tends to find one anyway. The zone for figures stayed the same, because the two mistakes outside it have probabilities of 0.002 and 0.996. To reach them, nearly every picture would have to be asked.

**Unsure cases go straight to Claude.** Was the local model bad, or its input? Both models got the same 84 questions (for captions a random sample):

| Right answers | Local model | Claude (simulated) |
|---|---|---|
| Pictures | 12 of 14 | 14 of 14 |
| Captions | 6 of 38 | 30 of 38 |
| Tables | 9 of 32 | 32 of 32 |

So it was mostly the model: it answered "none" to every caption and "different" to every table. The input had one problem too: the first caption prompt didn't say what the confidence means, and the local model always answered 0. With a clearer prompt it says 0.9, but its answers are no better. It is now off by default.

**Claude reads captions that Docling missed.** After these changes, 22 of the 49 caption mistakes were captions that Docling never read as text, so no choice between blocks could fix them. Now Claude gets the whole page with the figure outlined, and may answer that the caption is on the page but in none of the blocks. That adds text to a document, so there are rules:

- Only Claude may do it, and only for captions. The local model never gets a page.
- It has to read the caption twice: once from the page, once from a close-up, without knowing the first answer. If the letters and digits aren't the same, or one of the two confidences is under 0.8, nothing changes.
- If Docling did read the text after all, that block is linked and nothing is added.
- An added caption has an empty `orig`, and the pipeline prints its page for a person to check.

On dev, 12 captions were read, and all 12 are what the reviewers typed. Seeing the whole page also fixed 2 choices between blocks. No caption that was right before is wrong now, compared with the logistic regression alone.

## What is left

Of the 35 caption mistakes, 10 are captions that Docling never read. For 5 of them the logistic regression is sure of a wrong answer, so nobody is asked. Claude didn't see 3 as captions (they are part of a legend), and was just under the confidence limit for 2. In the others, the logistic regression is sure and wrong, or the second opinion is wrong too.

## How it was measured

- **Claude was simulated.** Claude Code answered the questions instead of the API: the same instructions, text and pictures, but several questions at a time, with the pictures shown smaller. It is not the model that the pipeline calls, so real scores can differ.
- **The answers were blind.** They came from sessions that saw only the questions, never the labels.
- **The zones and the questions were chosen on dev,** so these numbers are a bit optimistic. The table fixes come from 4 reports, the captions that were read from only 3. The [test reports](../README.md#results) haven't been scored with the cascade.

All versions: [results/cascade_dev_summary.csv](../results/cascade_dev_summary.csv).
