# Midpoint: explainer video script

Narrated, about 112 seconds, 1920×1080. Order: problem → context → solution → results → takeaway.
Every number on screen and in the voiceover comes from `results/results.json` (pre-registered) or `results/exploratory_*.json` (exploratory, labelled as such). Scenes 1–2 are illustrations.
Voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), voice "am_michael", run offline with kokoro-onnx. Music: synthesized, ducked under the voice.

## 1. Problem
**On screen:** a list of 150 key-value lines; a spotlight finds the first and last lines while the middle fades.

> Give a language model a long list, and ask about one item. It finds the first item, and often the last. The middle gets lost.
> This is called lost in the middle. It hurts retrieval, long documents, and every agent that reads its own history.

## 2. Context
**On screen:** two fix cards: query-first (question before the data) and attention calibration (divide out the measured positional bias).

> Two fixes have been proposed. Ask the question before the data, so the model knows what to look for.
> Or measure the model's positional bias in attention, and divide it out. Both were shown on large, instruction-tuned models.

## 3. Our study
**On screen:** three GPT-2 sizes, two list lengths (K = 50, 150), seven answer positions; logo and pre-registration badge.

> We tested both on GPT-2 small, medium and large, with a key-value list of fifty or a hundred and fifty lines, and the answer moved through seven positions.
> We call it Midpoint. Every hypothesis was written down before the first run.

## 4. Results
**On screen:** accuracy by position for each model (first slot 100%, middle near chance); query-first change per model (medium +22 pts in the middle, small and large down); calibrated accuracy collapsing to 0–6%; the K = 150 attention profile of GPT-2 large (sink 25%, list ≈ 4e-4 per token). Exploratory tiles: 26% of wrong answers copy line 1 (vs 1–2% expected); gentle calibration +4.6 pts overall at K = 150 (+1.8 at K = 50).

> The middle is lost. But the curve is not a U. The first line is right every time, and the last line barely recovers. The largest model was the least accurate.
> Asking the question first helped one model of three, by twenty-two points in the middle. It hurt the others.
> And dividing out the positional bias sent every model to chance. Across the list, attention is close to zero, and dividing by near-zero explodes.
> Two checks we added afterwards. About a quarter of wrong answers simply copy the first line. And a gentler, tuned calibration avoids the collapse, and gains two to five points, mostly near the start of the list.

## 5. Takeaway
**On screen:** takeaway line, then logo, repo link and Colab badge.

> Measure position bias on your own model before you trust a fix. In small models, the middle is lost because the start wins.
> Midpoint. Paper, code, and a Colab notebook. Open source.
