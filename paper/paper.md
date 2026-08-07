---
title: "Midpoint: Lost in the Middle in GPT-2 Key-Value Retrieval, and Two Inference-Time Fixes"
author: "Vaibhav Kapoor"
abstract: |
  Language models use the start and end of a long input better than its middle. Two inference-time fixes have been proposed: announcing the query before the data, and dividing attention by a measured positional bias. Both were shown on large instruction-tuned models. We test the effect and both fixes, with pre-registered hypotheses, on GPT-2 small, medium and large, in a key-value retrieval task where the gold line is moved through seven positions of a 50- or 150-line list (about 230 and 630 tokens; 280 prompts per cell). **H1 holds:** at K = 150 the first line beats the middle three by 78, 77 and 88 points. But the curve is mostly primacy, not a U: the first line is answered correctly in every prompt, the last line barely recovers, and the largest model is the least accurate (26% vs 33% and 38%). **H2 fails:** announcing the query first raised middle accuracy by 22 points for GPT-2 medium (95% CI [14, 30]), but widened the gap by 11 points for GPT-2 small and left GPT-2 large unchanged. **H3 fails:** dividing the answer token's attention by its positional profile (α = 1, as pre-registered) drove every model to near chance, because that profile is near zero across the list. In exploratory analyses, about a quarter of GPT-2 small's wrong answers copy the first line's value (vs 1–2% expected), so part of the perfect first slot is a default answer; a smoothed, floored calibration with a tuned strength avoids the collapse and gains 1.8–4.6 points overall on GPT-2 small, but little in the middle. The lesson for practitioners is to measure position bias on their own model before adopting a fix. We release the code (GPT-2 in plain numpy), every prompt's scores, the attention profiles and a Colab notebook.
---

# 1. Problem statement

Language models use the start and the end of a long input better than its middle. Liu et al. [1] showed this "lost in the middle" U-curve on multi-document question answering and on synthetic key-value retrieval: accuracy is highest when the relevant item is first or last, and drops when it sits in between. Two inference-time fixes have been proposed. Liu et al. found that announcing the query *before* the data ("query-aware contextualization") nearly solves key-value retrieval for decoder-only models. Hsieh et al. [2] found a matching U-shaped bias in attention itself, and removed it by subtracting a positional bias measured on a dummy document ("found in the middle").

Most of this evidence comes from instruction-tuned models with windows of 4K tokens or more. We ask whether the effect, and the two fixes, carry over to small base models at a few hundred tokens, where every quantity can be measured exactly:

* **Q1.** Do GPT-2 small, medium and large lose information in the middle of a key-value list?
* **Q2.** Does announcing the query first flatten the position curve?
* **Q3.** Does calibrating the answer token's attention for position recover the middle?

# 2. Hypotheses (pre-registered)

The task, models, conditions, metric, hypotheses and tests were written down before any run on the test or calibration seeds ([`PREREGISTRATION.md`](PREREGISTRATION.md)). The only earlier run was a timing pilot on a seed that was never used again; it printed nine top-1 hits on GPT-2 small that hinted at primacy, and that is disclosed in the pre-registration. All three hypotheses are at K = 150 list lines; K = 50 is a secondary result.

* **H1 (lost in the middle exists).** For every model, the best edge slot (first or last, chosen on the data) beats the mean of the three middle slots by at least 10 points of candidate accuracy, with a 95% bootstrap CI that excludes 0.
* **H2 (query first flattens the curve).** For every model, the edge-minus-middle gap is smaller with the query announced first than in the base layout: the paired 95% CI of the change is below 0.
* **H3 (calibration recovers the middle).** Averaged over the three models, calibration raises middle-slot accuracy by at least 5 points and lowers accuracy over all seven slots by no more than 2 points.

# 3. Related work

**Lost in the middle.** Liu et al. [1] introduced the U-curve and the key-value retrieval task we adapt. Wu et al. [3] show that the causal mask alone pushes attention toward early positions as layers stack, while relative position encodings favour nearby tokens. Their analysis predicts primacy even in a model with learned absolute positions such as GPT-2.

**Fixes.** Hsieh et al. [2] model the attention a document receives as relevance plus a positional bias, estimate the bias with a dummy document, and remove it; they report RAG gains of up to 10 points. Peysakhovich and Lerer [5] reorder documents by the attention they receive, at the cost of extra forward passes. An et al. [4] fix the problem in training, fine-tuning on synthetic contexts where the answer can be anywhere (IN2 training); FILM-7B largely removes the U-curve on their probes.

**Mechanisms.** Small models do key-value lookup with induction-style copy heads [6]. The first token absorbs a large share of attention as an "attention sink" [7]; our calibration leaves it untouched.

**Our contribution** is a pre-registered, exactly controlled test of both inference-time fixes on small base models, where the gold position is known, every prompt of a length has the same token count, and the whole pipeline runs on a laptop CPU in plain numpy.

# 4. Method

## 4.1 Task
Key-value retrieval in the style of Liu et al. A short header, then K lines `word: NNN`, then `The code for word is listed above.` and `word:`. The model must produce ` NNN`. Keys are common English words (wordfreq rank 300–5,000, 4–8 letters) that GPT-2 encodes as one token with and without a leading space (1,572 words). Values are the 405 three-digit numbers that GPT-2 encodes as one token. Keys and values are distinct within a prompt. K ∈ {50, 150} gives prompts of about 230 and 630 tokens, inside GPT-2's 1,024-token window.

To isolate position, each base example's K pairs keep their relative order and only the gold pair moves, to 7 slots evenly spaced from the first line to the last (fractions 0, 1/6, …, 1). With 40 base examples (test seed 2026), each model, K and condition has 280 prompts, and all prompts of one K have the same number of tokens.

## 4.2 Models and conditions
GPT-2 small (124M), medium (355M) and large (774M), the original OpenAI checkpoints, in float32 numpy.

1. **base**: the layout above.
2. **query_first**: the header also says `We will ask for the code of word.` before the list.
3. **calibrated**: base layout. In every layer and head, the last token's attention over the list tokens is divided by the mean attention profile b(j) that the last token pays to position j, measured on 32 calibration prompts (seed 4242, gold slot random, same layout), and renormalised so the list keeps its total attention. Attention to the header, the query line and the first token is unchanged. Exponent α = 1. The profile is estimated per model and per K.

## 4.3 Metric and statistics
**Candidate accuracy** (primary): the gold value has the highest log-probability among the K values in the list. This removes failures to produce a number at all, which are common in small base models. Chance is 1/K. Confidence intervals are 2,000-resample bootstraps over the 40 base examples (seed 11), paired across conditions because the conditions share base examples.

# 5. Results

All numbers are candidate accuracy on 280 prompts per cell (40 base examples × 7 gold slots). Figure 1 shows every curve and Table 1 every cell (`paper/tables.md`).

![Candidate accuracy by the position of the answer in the list. Shaded: 95% bootstrap CI. Dotted: chance (1/K).](figures/fig1_accuracy_by_position.png)

## 5.1 H1: the middle is lost, and the curve is mostly primacy (supported)

At K = 150, the first slot beats the middle three by **78 points** for GPT-2 small (95% CI [67, 88]), **77** for medium ([66, 87]) and **88** for large ([79, 97]). H1 holds for every model. The shape, though, is not the U of Liu et al. The first line is answered correctly in **every** prompt, for every model and both lengths. The last line is barely better than the middle: at K = 150 it scores 20%, 42% and 15% against middle means of 22%, 23% and 12%. Only at K = 50, and only for the two larger models, is there a visible rise at the end (60% and 68%).

Two more points stand out. Accuracy falls sharply with list length (small: 57% → 33% from K = 50 to 150; large: 59% → 26%), and **the largest model is not the best at K = 150** (small 33%, medium 38%, large 26%). On this task, scale did not buy robustness to position.

## 5.2 H2: announcing the query first does not reliably help (not supported)

H2 needed the edge-minus-middle gap to shrink for every model. It shrank for GPT-2 medium only: −22 points ([−30, −14]), with middle accuracy **+22 points** ([+14, +30]) and overall accuracy +12 ([+6, +18]). For GPT-2 small the gap **grew** by 11 points ([+3, +20]) and middle accuracy fell by 11; for large the change was +3 ([−5, +11]). At K = 50 the query-first curves tilt towards the start for every model: they gain on the early slots and lose on the late ones (large, last slot: 68% → 8%), and overall accuracy falls for all three (−2, −6 and −14 points). Announcing the query moves attention towards the start of the list; it does not flatten the curve.

## 5.3 H3: calibration collapses accuracy (not supported)

Calibration drove every model to near chance: K = 150 overall accuracy fell by **29 points** on average (to 3% from 32%), and middle accuracy by 16. H3 required +5 points in the middle and no more than −2 overall. The edge-minus-middle gap did shrink, by 74 to 83 points, but only because every slot fell to the floor; we do not count that as a flatter curve.

![The positional profile b(j) that the calibration divides by: mean attention of the last token at K = 150, averaged over layers and heads (log scale).](figures/fig3_attention_profile.png)

The reason is visible in Figure 3. The answer token's attention *is* U-shaped, as Hsieh et al. found for larger models. Averaged over layers and heads, the first token (the attention sink) takes 25–35% of it and the 12 tokens after the list take 33–35%, while the 600 list tokens share 29–39%, about 4 × 10⁻⁴ each. In single heads the profile is far more extreme: the median list entry is 10⁻⁵–10⁻⁴, and 22–38% of entries are below 10⁻⁶. Dividing by such a profile multiplies the attention on the least-attended list tokens by orders of magnitude, so the model attends to whatever the calibration prompts happened to ignore. On a 6-example diagnostic with GPT-2 small, α = 0.25 left accuracy unchanged, α = 0.5 cut it from 50% to 17% and α = 1 to 0%. The pre-registered α = 1 is the wrong strength for a token-level profile with near-zero entries.

## 5.4 Exploratory: a gentler calibration

*Not pre-registered.* We smoothed the profile along the list (12-token moving average), floored it at the larger of its per-head median and half its mean (leaving heads that ignore the list alone), chose α ∈ {0, 0.1, 0.25, 0.5, 1} on a separate tuning set (8 base examples × 7 slots, seed 777), and scored the chosen α once on the test prompts.

| GPT-2 small | α chosen | test accuracy (base → calibrated) | middle three, change [95% CI] | all slots, change [95% CI] |
|---|---:|---:|---:|---:|
| K = 50 | 0.1 | 56.8% → 58.6% | +1.7 [0.0, +4.2] | **+1.8 [+0.4, +3.9]** |
| K = 150 | 0.5 | 32.5% → 37.1% | +3.3 [−1.7, +8.3] | **+4.6 [+1.4, +8.2]** |

The repaired calibration no longer collapses: the tuning set picked a gentle strength (α = 0.1 at K = 50, 0.5 at K = 150; α = 1 scored 25% and 11% on it), and on the test prompts accuracy rose by 1.8 and 4.6 points overall, with CIs above zero. The gain in the middle three slots was smaller and its CIs include zero; at K = 150 most of it came from the first two slots after the start (1/6: 30% → 45%, 1/3: 30% → 40%). This is a modest, exploratory improvement on one model, tuned on 56 prompts; it is far from the 5-point middle gain H3 asked for, and we ran it on GPT-2 small only, for time.

## 5.5 Exploratory: is the perfect first slot a copying habit?

*Not pre-registered.* A model that answered with the first value in the list regardless of the key would also score 100% on the first slot. We recorded which line each wrong answer came from on the base prompts.

On GPT-2 small, when the gold pair was *not* on the first line, **26% of wrong answers** were the first line's value, at both lengths (K = 50: 25.6%; K = 150: 26.5%). If errors were spread evenly over the other lines, that share would be 2.0% and 0.7%. Wrong answers also lean early in general: the median wrong pick sits 15 lines (K = 50) and 45 lines (K = 150) *before* the gold line. So part of the perfect first slot is a default: when the model does not find the key, it often answers with the first value it saw. The first slot's 100% therefore overstates how well the model *retrieves* from the start; the drop in the middle, however, is real either way. (We ran this on GPT-2 small only, for time.)

# 6. Discussion

**Lost in the middle is real in small base models, but it is mostly "found at the start".** GPT-2 never misses the first line and recovers little at the end. Wu et al.'s analysis [3] predicts exactly this: the causal mask lets early tokens accumulate influence across layers, and GPT-2's learned absolute positions add no recency bias of their own. The U-curve that Liu et al. report for instruction-tuned models may need their instruction tuning or relative position encodings for its right-hand side.

**The query-first fix depends on the model.** It helped the one model whose base curve was flattest in the middle, and hurt the others. Liu et al. found it "nearly solves" key-value retrieval for larger decoder-only models; for small base models it shifts the bias rather than removing it. Anyone adopting it should measure it on their own model.

**Position calibration needs a gentle hand.** Hsieh et al. calibrate document-level attention, averaged over many tokens. At token level the profile has near-zero entries, and dividing by it is unstable. The fix needs smoothing, a floor and a tuned strength; with them (§5.4) it stops doing harm and gains a few points, mostly near the start of the list rather than in its middle.

# 7. Limitations

* Three base models of at most 774M parameters and at most 630 tokens. The results say nothing directly about instruction-tuned or long-context models.
* One synthetic task with word keys and number values. Real retrieval (documents, paraphrased evidence) may behave differently.
* 40 base examples per cell: CIs are about ±10 points per slot. The pre-registered hypotheses are well beyond that, but small differences between slots are not.
* Calibration used one profile per model and length, measured on 32 prompts. Profiles per head and per query, or document-level calibration, may behave better.
* §5.4 and §5.5 are exploratory and were designed after seeing the confirmatory results.

# 8. Conclusion

In GPT-2 key-value retrieval, the middle of a list is lost (H1 holds for all three sizes), but the curve is mostly primacy and the largest model is the least accurate on long lists. Announcing the query first helped one model of three and hurt the others (H2 fails). Dividing attention by its positional profile with α = 1 drove every model to near chance (H3 fails), because the profile is near zero across the list. In exploratory follow-ups on GPT-2 small, a smoothed, floored calibration with a tuned strength avoided the collapse and gained 1.8–4.6 points overall, but little in the middle, and about a quarter of wrong answers copied the first line. We release the code, every prompt's scores, the attention profiles and a Colab notebook that reproduces the position curve.

# References

1. N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, P. Liang. *Lost in the Middle: How Language Models Use Long Contexts.* TACL 12 (2024), 157–173. arXiv:2307.03172.
2. C.-Y. Hsieh, Y.-S. Chuang, C.-L. Li, Z. Wang, L. T. Le, A. Kumar, J. Glass, A. Ratner, C.-Y. Lee, R. Krishna, T. Pfister. *Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization.* Findings of ACL 2024. arXiv:2406.16008.
3. X. Wu, Y. Wang, S. Jegelka, A. Jadbabaie. *On the Emergence of Position Bias in Transformers.* ICML 2025. arXiv:2502.01951.
4. S. An, Z. Ma, Z. Lin, N. Zheng, J.-G. Lou, W. Chen. *Make Your LLM Fully Utilize the Context.* NeurIPS 2024. arXiv:2404.16811.
5. A. Peysakhovich, A. Lerer. *Attention Sorting Combats Recency Bias in Long Context Language Models.* arXiv:2310.01427, 2023.
6. C. Olsson et al. *In-context Learning and Induction Heads.* Transformer Circuits Thread, 2022.
7. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024. arXiv:2309.17453.
