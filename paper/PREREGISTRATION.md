# Pre-registration: Midpoint

Written on the day the experiment code was finished, before any run on the test or calibration seeds.

## Question
Do small pretrained language models lose information in the middle of a list, and can an inference-time fix (announcing the query first, or calibrating attention for position) recover it?

## What was run before this document
A feasibility and timing pilot on seed 999, a seed never used again. It checked that the prompt layout gives every prompt of a given list length the same number of tokens, and timed forward passes (GPT-2 small: 0.6 s per prompt at K = 50 and 2.0 s at K = 150; GPT-2 large: 4.4 s and 13 s, one CPU thread). The first version of the key list (a hand-written list of about 100 nouns) was too small for long lists and was replaced by the wordfreq-based list before any further run. On GPT-2 small the pilot also printed full-vocabulary top-1 hits for 9 prompts (K = 20, 40, 60 × first, middle, last slot): the first slot was right each time and the middle and last slots were wrong. That is a hint of a primacy effect, and it is disclosed here because it was seen before the hypotheses were written.

## Task
Key-value retrieval in the style of Liu et al. (TACL 2024). A short header, then K lines `word: NNN`, then `The code for word is listed above.` and `word:`; the model must produce ` NNN`.
- Keys: common English words (wordfreq rank 300–5,000, 4–8 letters) that GPT-2 encodes as one token with and without a leading space (`midpoint/words.txt`, 1,572 words).
- Values: 3-digit numbers that are one GPT-2 token (405 numbers). Keys and values within a prompt are distinct.
- List lengths K ∈ {50, 150}: about 240 and 700 tokens, inside GPT-2's 1,024-token window.
- Gold slot: the gold pair is moved to 7 slots, evenly spaced from the first to the last line (fractions 0, 1/6, …, 1). The other pairs keep their order, so only the gold position changes.
- 40 base examples per K (test seed 2026), so 280 prompts per (model, K, condition).

## Models
GPT-2 small (124M), medium (355M) and large (774M), original OpenAI checkpoints, run in float32 numpy.

## Conditions
1. **base**: the layout above.
2. **query_first**: the header also says `We will ask for the code of word.` before the list (Liu et al.'s query-aware contextualization).
3. **calibrated**: base layout. At the last token, in every layer and head, the attention over the list's tokens is divided by the mean attention profile b(j) that the last token pays to each position, measured on 32 calibration prompts (calibration seed 4242, gold slot random, same layout), and renormalised so the list keeps its total attention. Attention to the header, the query line and the first token is not changed. Exponent α = 1. The profile is estimated per model and per K.

## Metric
**Candidate accuracy** (primary): the gold value has the highest log-probability among the K values in the list. This removes failures to produce a number at all, which are common in small base models. Secondary: top-1 over the whole vocabulary, and the probability of the gold value normalised over the K candidates.

## Hypotheses (all at K = 150)
- **H1 (lost in the middle exists).** For every model, the best edge slot (first or last, chosen on the data) beats the mean of the three middle slots (fractions 1/3, 1/2, 2/3) by at least 10 points of candidate accuracy, with a 95% bootstrap CI over base examples that excludes 0.
- **H2 (query first flattens the curve).** For every model, the edge-minus-middle gap is smaller under query_first than under base: the paired 95% CI of the change is below 0.
- **H3 (calibration recovers the middle).** Averaged over the three models, calibration raises middle-slot candidate accuracy by at least 5 points, and lowers mean accuracy over all 7 slots by no more than 2 points.

## Analysis
Bootstrap over the 40 base examples (2,000 resamples, seed 11), paired across conditions because the same base examples are used. K = 50 is reported for every hypothesis as a secondary result. Anything else (other α, applying calibration to some layers only, attention-mass analyses, gpt2-xl) is labelled exploratory.

## What would change the conclusions
If base accuracy is near chance everywhere (1/K), the position question cannot be answered for that model. We will report that and not count it as evidence either way.
