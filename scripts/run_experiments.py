"""Run the pre-registered experiment and write results/results.json.

For every model and list length K: N_BASE base examples x the pre-registered slots, under three conditions:
  base        the query key is repeated only at the end (Liu et al.'s layout)
  query_first the query key is also announced before the list (query-aware contextualization)
  calibrated  base layout, with the last token's attention over the list divided by its positional profile
Raw scores go to results/raw/{model}_K{K}_{condition}.npz; an interrupted run resumes.

  python scripts/run_experiments.py              # everything
  python scripts/run_experiments.py --analyse    # only rebuild results.json
Env: MIDPOINT_MODELS (default "gpt2,gpt2-medium,gpt2-large"), MIDPOINT_BATCH (prompts per forward, default 8).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from midpoint import calibrate, load, task  # noqa: E402

MODELS = os.environ.get("MIDPOINT_MODELS", "gpt2,gpt2-medium,gpt2-large").split(",")
KS = (50, 150)
N_BASE, N_CAL = 40, 32
SLOT_FRACS = np.linspace(0, 1, 7)                      # 0, 1/6, ..., 1 of the way through the list
TEST_SEED, CAL_SEED = 2026, 4242
CONDITIONS = ("base", "query_first", "calibrated")
RAW = ROOT / "results" / "raw"
BATCH = int(os.environ.get("MIDPOINT_BATCH", 8))
B, RNG = 2000, np.random.default_rng(11)


def slots(K):
    return [int(round(f * (K - 1))) for f in SLOT_FRACS]


def encode(tok, text):
    e = tok.encode(text)
    return np.array(e.ids), e.offsets


def list_region(text, offsets):
    """Token slice covering the key-value lines."""
    a = text.index("\n\n") + 2
    a = text.index("\n\n", a) + 2 if text[a:].startswith("We will ask") else a
    b = text.index("\n\nThe code for")
    idx = [i for i, (s, e) in enumerate(offsets) if s >= a and e <= b + 1]
    return slice(idx[0], idx[-1] + 1)


def build(tok, K, seed, n, query_first=False, all_slots=True):
    """Prompts (P, n_tok), gold token ids (P,), candidate ids (P, K), slot index (P,), base example (P,), region."""
    rng = np.random.default_rng(seed + K)
    ids, gold, cands, slot_of, base_of, region = [], [], [], [], [], None
    for e in range(n):
        keys, vals, g = task.make_example(rng, tok, K)
        for si, s in enumerate(slots(K) if all_slots else [int(rng.integers(K))]):
            text, ans = task.prompt(keys, vals, g, s, query_first=query_first)
            x, off = encode(tok, text)
            r = list_region(text, off)
            assert region is None or (r == region and len(x) == len(ids[0])), "prompts must share one layout"
            region = r
            ids.append(x)
            gold.append(tok.encode(ans).ids[0])
            cands.append([tok.encode(f" {v}").ids[0] for v in vals])
            slot_of.append(si)
            base_of.append(e)
    return np.stack(ids), np.array(gold), np.array(cands), np.array(slot_of), np.array(base_of), region


def score(model, ids, gold, cands, hook=None):
    last = ids.shape[1] - 1
    out = {"cand_correct": [], "top1_correct": [], "gold_logp": [], "gold_cand_prob": []}
    for s in range(0, len(ids), BATCH):
        lp, _ = model.forward(ids[s:s + BATCH], rows=[last], hook=hook)
        lp = lp[:, 0]
        g, c = gold[s:s + BATCH], cands[s:s + BATCH]
        cl = np.take_along_axis(lp, c, 1)
        gl = lp[np.arange(len(g)), g]
        out["cand_correct"].append(cl.max(1) <= gl)
        out["top1_correct"].append(lp.argmax(1) == g)
        out["gold_logp"].append(gl)
        out["gold_cand_prob"].append(np.exp(gl - np.logaddexp.reduce(cl, 1)))
    return {k: np.concatenate(v) for k, v in out.items()}


def run_model(name):
    model, tok = None, None
    for K in KS:
        for cond in CONDITIONS:
            path = RAW / f"{name}_K{K}_{cond}.npz"
            if path.exists():
                continue
            if model is None:
                model, tok = load(name)
            t0 = time.time()
            ids, gold, cands, slot_of, base_of, region = build(tok, K, TEST_SEED, N_BASE, query_first=cond == "query_first")
            hook = None
            if cond == "calibrated":
                cal = build(tok, K, CAL_SEED, N_CAL, all_slots=False)
                assert cal[5] == region and cal[0].shape[1] == ids.shape[1]
                bias = calibrate.profile(model, cal[0], BATCH)
                np.save(RAW / f"{name}_K{K}_profile.npy", bias)
                hook = calibrate.hook(bias, region)
            r = score(model, ids, gold, cands, hook)
            np.savez(path, slot=slot_of, base=base_of, n_tokens=ids.shape[1], **r)
            print(f"{name} K={K} {cond}: {ids.shape[0]} prompts of {ids.shape[1]} tokens, "
                  f"cand acc {r['cand_correct'].mean():.3f} ({time.time() - t0:.0f}s)", flush=True)


def boot(x):
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def per_base(r, metric, slot_sel):
    """Per base example: mean of `metric` over the selected slots -> (N_BASE,)."""
    m = r[metric].astype(float)
    sel = np.isin(r["slot"], slot_sel)
    return np.array([m[(r["base"] == e) & sel].mean() for e in np.unique(r["base"])])


EDGES, MIDDLE = (0, 6), (2, 3, 4)                       # slot indices: first/last vs the middle three


def gap(r, metric="cand_correct"):
    """Per base example: best edge slot (chosen on the pooled data) minus the middle-three mean."""
    m = r[metric].astype(float)
    edge = max(EDGES, key=lambda s: m[r["slot"] == s].mean())
    return per_base(r, metric, [edge]) - per_base(r, metric, MIDDLE), edge


def analyse():
    res = {"Ks": KS, "slot_fracs": SLOT_FRACS.tolist(), "n_base": N_BASE, "models": {}}
    for name in MODELS:
        res["models"][name] = {}
        for K in KS:
            d = {}
            raws = {c: dict(np.load(RAW / f"{name}_K{K}_{c}.npz")) for c in CONDITIONS if (RAW / f"{name}_K{K}_{c}.npz").exists()}
            for c, r in raws.items():
                curve = [per_base(r, "cand_correct", [s]) for s in range(len(SLOT_FRACS))]
                g, edge = gap(r)
                d[c] = {"n_tokens": int(r["n_tokens"]),
                        "cand_acc_by_slot": [float(x.mean()) for x in curve],
                        "cand_acc_by_slot_ci": [boot(x) for x in curve],
                        "top1_acc_by_slot": [float(per_base(r, "top1_correct", [s]).mean()) for s in range(len(SLOT_FRACS))],
                        "gold_cand_prob_by_slot": [float(per_base(r, "gold_cand_prob", [s]).mean()) for s in range(len(SLOT_FRACS))],
                        "mean_cand_acc": float(r["cand_correct"].mean()),
                        "best_edge_slot": int(edge), "edge_minus_middle": float(g.mean()), "edge_minus_middle_ci": boot(g)}
            if "base" in raws:
                gb, _ = gap(raws["base"])
                for c in ("query_first", "calibrated"):
                    if c in raws:
                        gc, _ = gap(raws[c])
                        mid = per_base(raws[c], "cand_correct", MIDDLE) - per_base(raws["base"], "cand_correct", MIDDLE)
                        allm = per_base(raws[c], "cand_correct", list(range(len(SLOT_FRACS)))) \
                            - per_base(raws["base"], "cand_correct", list(range(len(SLOT_FRACS))))
                        d[f"{c}_vs_base"] = {"gap_change": float((gc - gb).mean()), "gap_change_ci": boot(gc - gb),
                                             "middle_change": float(mid.mean()), "middle_change_ci": boot(mid),
                                             "overall_change": float(allm.mean()), "overall_change_ci": boot(allm)}
            res["models"][name][str(K)] = d
    Kh = str(max(KS))
    M = res["models"]
    have = lambda c: all(c in M[m].get(Kh, {}) for m in MODELS)  # noqa: E731
    if have("base"):
        res["H1"] = {m: {"gap": M[m][Kh]["base"]["edge_minus_middle"], "ci": M[m][Kh]["base"]["edge_minus_middle_ci"]} for m in MODELS}
        res["H1"]["supported"] = all(v["gap"] >= 0.10 and v["ci"][0] > 0 for k, v in res["H1"].items() if k in MODELS)
    if have("base") and have("query_first"):
        res["H2"] = {m: M[m][Kh]["query_first_vs_base"] for m in MODELS}
        res["H2"]["supported"] = all(res["H2"][m]["gap_change_ci"][1] < 0 for m in MODELS)
    if have("base") and have("calibrated"):
        mids = np.mean([M[m][Kh]["calibrated_vs_base"]["middle_change"] for m in MODELS])
        alls = np.mean([M[m][Kh]["calibrated_vs_base"]["overall_change"] for m in MODELS])
        res["H3"] = {"per_model": {m: M[m][Kh]["calibrated_vs_base"] for m in MODELS},
                     "mean_middle_change": float(mids), "mean_overall_change": float(alls),
                     "supported": bool(mids >= 0.05 and alls >= -0.02)}
    (ROOT / "results" / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("H1", "H2", "H3") if k in res}, indent=1))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if "--analyse" not in sys.argv:
        for name in MODELS:
            run_model(name)
    analyse()


if __name__ == "__main__":
    main()
