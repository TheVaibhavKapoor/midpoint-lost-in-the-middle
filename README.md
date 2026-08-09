<p align="center">
  <img src="assets/logo.svg" alt="Midpoint" width="600">
</p>

<p align="center">
  <b>Language models lose information in the middle of a long input. Do small base models, and do the two proposed inference-time fixes work?<br>A pre-registered study on GPT-2: the middle is lost, mostly because the start wins, and neither fix helped as pre-registered.</b>
</p>

<p align="center">
  <a href="paper/paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-F472B6"></a>
  <a href="https://colab.research.google.com/github/TheVaibhavKapoor/midpoint-lost-in-the-middle/blob/main/notebooks/midpoint_colab_demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="paper/PREREGISTRATION.md"><img alt="Pre-registered" src="https://img.shields.io/badge/hypotheses-pre--registered-22D3EE"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0F172A">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3D6FB6">
  <img alt="Tests" src="https://img.shields.io/badge/tests-5%20passing-2EA043">
  <img alt="numpy" src="https://img.shields.io/badge/GPT--2-plain%20numpy-94A3B8">
</p>

<p align="center">
  <a href="assets/midpoint-explainer.mp4"><img src="assets/midpoint-explainer.jpg" width="720" alt="Watch the narrated explainer"></a><br>
  <sub>▶ <a href="assets/midpoint-explainer.mp4">Watch the narrated explainer</a> · <a href="assets/midpoint-teaser.mp4">teaser</a></sub>
</p>

---

## The problem: lost in the middle

Ask a language model about one item in a long list, and it does best when the item is first or last and worst when it sits in the middle (Liu et al., TACL 2024). Two inference-time fixes have been proposed: **ask first** (announce the question before the data) and **calibrate attention** (measure the model's positional bias in attention and divide it out; Hsieh et al., Findings of ACL 2024). Both were shown on large instruction-tuned models.

This is problem **#8** in my series on 100 open problems in AI.

## What we found

Key-value retrieval: a list of K lines `word: NNN`, then `word:`. The answer line is moved through 7 positions, first to last. GPT-2 small, medium and large; K = 50 and 150 (about 230 and 630 tokens); 280 prompts per cell. Accuracy is over the K values in the list.

| GPT-2, K = 150 | first | middle three | last | mean |
|---|---:|---:|---:|---:|
| small | 100% | 22% | 20% | 32.5% |
| medium | 100% | 23% | 42% | 37.5% |
| large | 100% | 12% | 15% | 25.7% |

* ✅ **H1:** the middle is lost. First line minus the middle three: **+78, +77 and +88 points** (all CIs far above 0). But the curve is mostly **primacy**, not a U: the first line is right in every prompt, the last barely recovers, and the largest model is the least accurate.
* ❌ **H2:** asking first flattens the curve only for **GPT-2 medium** (middle **+22 points** [+14, +30]). For small it made the gap 11 points *wider*; for large, no change.
* ❌ **H3:** dividing attention by its positional profile (α = 1, as pre-registered) sends **every model to near chance** (0.4–6%; chance is 0.7–2%). The answer token's attention over the list is near zero (often below 10⁻⁶ in a head), so dividing by it explodes.
* 🔍 **Exploratory:** about **26%** of GPT-2 small's wrong answers copy the first line's value (1–2% expected), so part of the perfect first slot is a default answer. A smoothed, floored calibration with a tuned strength avoids the collapse and gains **+1.8 and +4.6 points** overall (K = 50, 150; CIs above 0), but little in the middle.

<p align="center"><img src="paper/figures/fig1_accuracy_by_position.png" width="760" alt="Accuracy by the position of the answer, three models, two list lengths, three conditions"></p>

**The takeaway:** measure position bias on your own model before you trust a fix. In small base models the middle is lost because the start wins, and the same "fix" helped one model and hurt the next.

Full details are in the [paper](paper/paper.pdf) ([markdown](paper/paper.md)).

## Use it

There is no drop-in setup for Claude Code or Codex here: neither fix worked reliably enough to recommend, and the useful lesson is to test on your own model. The code is a small, tested harness for doing that on any GPT-2 checkpoint in plain numpy:

```python
import sys; sys.path.insert(0, "scripts")
import run_experiments as R
from midpoint import load, calibrate

model, tok = load("gpt2")
ids, gold, cands, slot, base, region = R.build(tok, K=50, seed=7, n=10)          # 10 lists x 7 positions
r = R.score(model, ids, gold, cands)                                              # per-prompt candidate accuracy
print([r["cand_correct"][slot == s].mean() for s in range(7)])                    # the position curve
```

`calibrate.hook(profile, region, alpha=...)` applies the attention calibration; `scripts/exploratory_calibration.py` has the smoothed, floored, tuned version.

## Reproduce every number (CPU)

```bash
git clone https://github.com/TheVaibhavKapoor/midpoint-lost-in-the-middle
cd midpoint-lost-in-the-middle
pip install -r requirements.txt
python -m pytest -q tests                        # 5 tests
python scripts/run_experiments.py                # 3 models x 2 lengths x 3 conditions; about 10 hours on 2 CPU threads
python scripts/make_figures.py                   # paper/figures/*.png and paper/tables.md
python scripts/exploratory_calibration.py        # exploratory: gentler calibration
python scripts/exploratory_first_item.py         # exploratory: do wrong answers copy the first line?
```

GPT-2 weights are downloaded from the original checkpoints on first use. Every prompt's scores are saved in `results/raw/`, with the attention profiles; interrupted runs resume. The [Colab notebook](notebooks/midpoint_colab_demo.ipynb) reproduces the position curve for GPT-2 small in a few minutes.

## Repository

```
midpoint/        gpt2.py (GPT-2 in numpy, with an attention hook), task.py (key-value lists), calibrate.py
scripts/         run_experiments.py, make_figures.py, exploratory_*.py, make_wordlist.py
paper/           paper.md / .pdf, PREREGISTRATION.md, figures/, tables.md
literature/      review of 5 key papers on lost in the middle
results/         results.json, exploratory_*.json, raw/ (every prompt's scores, attention profiles)
notebooks/       Colab demo
video/           script and source for the explainer video
```

## Citation

```bibtex
@misc{kapoor2026midpoint,
  title  = {Midpoint: Lost in the Middle in GPT-2 Key-Value Retrieval, and Two Inference-Time Fixes},
  author = {Kapoor, Vaibhav},
  year   = {2026},
  url    = {https://github.com/TheVaibhavKapoor/midpoint-lost-in-the-middle}
}
```

MIT licence. Part of a series working through 100 open problems in AI, one at a time.
