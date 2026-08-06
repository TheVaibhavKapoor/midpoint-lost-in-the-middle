"""EXPLORATORY (not pre-registered): can a gentler calibration avoid the collapse of the pre-registered one?

The pre-registered calibration divides the last token's attention by the positional profile b(j) with alpha = 1.
In the list region b is close to zero for most tokens (median ~1e-4 on GPT-2), so dividing by it boosts
whatever tokens the calibration prompts happened to ignore, and accuracy collapses. This script tries the
obvious repair, chosen before looking at test scores:

  1. smooth b along the list with a moving average over `win` tokens (one list line is about 4 tokens),
  2. floor it at the larger of its per-head median and half its mean inside the list region
     (heads that put no attention on the list are left alone),
  3. pick alpha in ALPHAS on a separate tuning set (its own seed), by candidate accuracy.

The chosen alpha is then scored once on the same test prompts as the main experiment and compared with the
saved `base` scores, with paired bootstrap CIs over base examples. Writes results/exploratory_calibration.json.

  python scripts/exploratory_calibration.py              # MIDPOINT_EXPL="gpt2:50,gpt2:150,gpt2-medium:50"
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts" / "run_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)
calibrate, load = rx.calibrate, rx.load

ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0)
TUNE_SEED, N_TUNE, WIN = 777, 8, 12
JOBS = [(m, int(k)) for m, k in (x.split(":") for x in os.environ.get(
    "MIDPOINT_EXPL", "gpt2:50,gpt2:150,gpt2-medium:50").split(","))]
OUT = ROOT / "results" / "exploratory_calibration.json"


def soften(bias: np.ndarray, region: slice, win: int = WIN) -> np.ndarray:
    """Moving-average the profile over the list region, then floor it at the per-head median there."""
    b = bias.copy()
    r = b[..., region]
    k = np.ones(win) / win
    sm = np.apply_along_axis(lambda v: np.convolve(np.pad(v, (win // 2, win - 1 - win // 2), mode="edge"), k, "valid"), -1, r)
    floor = np.maximum(np.median(sm, -1, keepdims=True), 0.5 * sm.mean(-1, keepdims=True))
    out = np.maximum(sm, floor)
    dead = (floor <= 1e-9).squeeze(-1)                              # heads that ignore the list: leave them alone
    out[dead] = 1.0
    b[..., region] = out
    return b


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, K in JOBS:
        key = f"{name}_K{K}"
        if key in res:
            continue
        t0 = time.time()
        model, tok = load(name)
        prof = np.load(rx.RAW / f"{key}_profile.npy")
        tune = rx.build(tok, K, TUNE_SEED, N_TUNE)
        b = soften(prof, tune[5])
        tune_acc = {}
        for a in ALPHAS:
            r = rx.score(model, tune[0], tune[1], tune[2], calibrate.hook(b, tune[5], alpha=a) if a else None)
            tune_acc[a] = float(r["cand_correct"].mean())
            print(f"{key} tune alpha={a}: {tune_acc[a]:.3f}", flush=True)
        best = max(ALPHAS, key=lambda a: (tune_acc[a], -a))          # ties go to the smaller alpha
        d = {"tune_acc": {str(a): v for a, v in tune_acc.items()}, "alpha": best}
        base = dict(np.load(rx.RAW / f"{key}_base.npz"))
        if best == 0.0:
            d["note"] = "alpha = 0 won on the tuning set: no calibration, identical to base"
        else:
            ids, gold, cands, slot_of, base_of, region = rx.build(tok, K, rx.TEST_SEED, rx.N_BASE)
            r = rx.score(model, ids, gold, cands, calibrate.hook(b, region, alpha=best))
            r.update(slot=slot_of, base=base_of)
            allslots = list(range(len(rx.SLOT_FRACS)))
            mid = rx.per_base(r, "cand_correct", rx.MIDDLE) - rx.per_base(base, "cand_correct", rx.MIDDLE)
            allm = rx.per_base(r, "cand_correct", allslots) - rx.per_base(base, "cand_correct", allslots)
            d.update(test_acc=float(r["cand_correct"].mean()), base_acc=float(base["cand_correct"].mean()),
                     test_acc_by_slot=[float(r["cand_correct"][slot_of == s].mean()) for s in allslots],
                     middle_change=float(mid.mean()), middle_change_ci=rx.boot(mid),
                     overall_change=float(allm.mean()), overall_change_ci=rx.boot(allm))
        d["seconds"] = round(time.time() - t0)
        res[key] = d
        OUT.write_text(json.dumps(res, indent=1))
        print(key, json.dumps(d), flush=True)


if __name__ == "__main__":
    main()
