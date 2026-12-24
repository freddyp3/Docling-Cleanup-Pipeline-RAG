# Improving the cascade

How the second opinion for unsure cases went from almost no effect to 37 % fewer mistakes on dev and 24 % fewer on test, and what didn't work.

Words used here: **dev** is the 35 reports the pipeline was built on. Every report is scored by models that never saw its company. **Test** is 15 reports from other companies. The **local VLM** is Qwen2.5-VL 3B, a small vision model that runs on the same machine. **Claude** was simulated for these numbers, see [How it was measured](#how-it-was-measured).

> The caption numbers on this page are from before [the caption step read the PDF's own text](caption_correction.md). Without Claude it now gets 98.1 % right on dev and 95.1 % on test, more than with Claude here. What Claude adds to that hasn't been measured.

## Result

An unsure case goes from the logistic regression to Claude. Mistakes:

| | Dev: logistic regression alone | Dev: with Claude | Test: logistic regression alone | Test: with Claude |
|---|---|---|---|---|
| Furniture left in (logos, headers and so on) | 7 | 1 | 13 | 3 |
| Real figures removed | 1 | 1 | 6 | 6 |
| Captions wrong, missing or too many | 61 | 41 | 76 | 67 |
| Tables joined wrongly, or not joined | 24 | 16 | 9 | 3 |
| **Total** | **93** | **59** | **104** | **79** |

Out of 2,107 real figures, 4,466 pieces of furniture and 1,086 pairs of tables on dev, and 1,057, 4,770 and 1,116 on test. Caption accuracy goes from 97.1 % to 98.1 % on dev, and from 92.8 % to 93.7 % on test. No caption that was right before is wrong now.

That takes about 5 questions per report. To cut costs, the local VLM can go first (`VLM_ENABLED=true`): it settles 23 of 180 cases on dev and 22 of 84 on test, so Claude isn't needed for those. The totals are then 67 on dev and 81 on test.

## Where it started

In the first cascade, the local VLM decided whenever it was sure, and Claude was asked only if it wasn't. That fixed 4 mistakes, all of them Claude's. Three causes:

1. **The right answer wasn't offered.** 22 of the 43 unsure captions were wrong, and in 16 of them the true caption wasn't among the choices.
2. **Most mistakes weren't marked as unsure.** Only 65 cases were asked. Many mistakes had a probability a bit outside that zone.
3. **The local VLM was sure and wrong,** so Claude was never asked.

## What changed

The counts in this part are from development, before the [caption labels were checked again](caption_correction.md#the-labels-were-checked-again) and the caption model was retrained. The table above and the comparison of the local VLM's roles are from after that.

**Better caption questions.** The models now also get nearby text that the logistic regression skips, figure captions from the pages before and after, and the places of the other figures. Together with the wider zone below, the mistakes that an answer could fix went from 7 to 20.

**Wider zones, where they pay off.** All zones were compared with the same answers:

| Step | Asked when the probability is | Mistakes fixed | New mistakes |
|---|---|---|---|
| Captions | 0.2 to 0.5 (as before) | 1 | 0 |
| | below 0.8 | 12 | 19 |
| | **0.1 to 0.8** | **10** | **1** |
| Tables | 0.3 to 0.5 (as before) | 2 | 0 |
| | **0.2 to 0.9** | **8** | **0** |

Asking about every unlikely caption made things worse: when a figure has no caption, the model tends to find one anyway. The zone for figures stayed the same, because the two mistakes outside it have probabilities of 0.002 and 0.996. To reach them, nearly every picture would have to be asked.

**The local VLM has to agree.** Was the local VLM bad, or its input? Both models got the same 84 questions (for captions a random sample):

| Right answers | Local VLM | Claude (simulated) |
|---|---|---|
| Pictures | 12 of 14 | 14 of 14 |
| Captions | 6 of 38 | 30 of 38 |
| Tables | 9 of 32 | 32 of 32 |

So it was mostly the model: it answers "none" to every caption question and "different" to every table question, with a confidence of 0.8 or more. A higher limit for its confidence can't fix that. What does help is a second condition: for captions and tables, its answer only counts if the logistic regression says the same. If the two disagree, Claude decides. For pictures it still decides alone when it's sure. On dev:

| Role of the local VLM | Mistakes | Cases that go to Claude |
|---|---|---|
| Decides whenever it's sure | 201 | 4 of 180 |
| Has to agree with the logistic regression | 67 | 157 of 180 |
| **Left out** (the default) | **59** | all |

Leaving it out gives 8 mistakes fewer on dev and 2 fewer on test, so that is the default. With a better local model, set by `VLM_MODEL`, that can change.

**Claude reads captions that Docling missed.** Many of the caption mistakes are captions that Docling never read as text, so no choice between blocks can fix them. Now Claude gets the whole page with the figure outlined, and may answer that the caption is on the page but in none of the blocks. That adds text to a document, so there are rules:

- Only Claude may do it, and only for captions. The local VLM never gets a page.
- It has to read the caption twice: once from the page, once from a close-up, without knowing the first answer. If the letters and digits aren't the same, or one of the two confidences is under 0.8, nothing changes.
- If Docling did read the text after all, that block is linked and nothing is added.
- An added caption has an empty `orig`, and the pipeline prints its page for a person to check.

On dev, 9 captions were read, and all 9 are what the reviewers typed. On test, none was read.

## What is left

- **Captions that Docling never read:** 23 of the 41 caption mistakes on dev, 35 of 67 on test. For most of those (14 and 31), nobody is asked: the logistic regression is sure of another block, or has no block at all near the figure. On test, 25 are in one report.
- **Other captions:** in 17 of the other 18 on dev and 27 of 32 on test, the logistic regression is sure and wrong.

## How it was measured

- **The local VLM is the real one.** It answered every question on a laptop, in about 4 seconds each.
- **Claude was simulated.** Claude Code answered the questions instead of the API: the same instructions, text and pictures, but several questions at a time, with the pictures shown smaller. It is not the model that the pipeline calls, so real scores can differ.
- **The answers were blind.** They came from sessions that saw only the questions, never the labels.
- **Answers vary a bit.** In an earlier round on dev, 12 captions were read instead of 9: the other 3 texts were the same but had a confidence of 0.8 or a bit more then and 0.75 now, just under the limit. The limit wasn't changed for that.
- **The zones, the questions and the role of the local VLM were chosen on dev,** so the dev numbers are a bit optimistic. The table fixes and the captions that were read come from a few reports. Test was scored twice, without and with the local VLM, and nothing was changed because of its scores.

All versions: [results/cascade_dev_summary.csv](../results/cascade_dev_summary.csv) and [results/cascade_test_summary.csv](../results/cascade_test_summary.csv).
