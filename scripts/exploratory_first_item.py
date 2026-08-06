"""EXPLORATORY (not pre-registered): is the perfect first slot a real primacy effect, or a habit of answering
with the first value in the list?

On the base test prompts, record which list line the model's top candidate comes from. If the model simply
copied the first value, then when the gold pair is elsewhere its answer would come from line 0 far more often
than from any other wrong line. Writes results/exploratory_first_item.json.

  python scripts/exploratory_first_item.py            # MIDPOINT_FI="gpt2:50,gpt2:150,gpt2-medium:50"
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts" / "run_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

JOBS = [(m, int(k)) for m, k in (x.split(":") for x in os.environ.get(
    "MIDPOINT_FI", "gpt2:50,gpt2:150,gpt2-medium:50").split(","))]
OUT = ROOT / "results" / "exploratory_first_item.json"


def line_of_values(K, slot, gold):
    """Value index (into `vals`) shown on each list line when the gold pair sits at `slot` (task.prompt's order)."""
    order = [i for i in range(K) if i != gold]
    order.insert(slot, gold)
    return order


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, K in JOBS:
        key = f"{name}_K{K}"
        if key in res:
            continue
        model, tok = rx.load(name)
        ids, gold, cands, slot_of, base_of, region = rx.build(tok, K, rx.TEST_SEED, rx.N_BASE)
        # recover each prompt's gold index and line order from the same generator the build used
        rng = np.random.default_rng(rx.TEST_SEED + K)
        golds = []
        for e in range(rx.N_BASE):
            _, _, g = rx.task.make_example(rng, tok, K)
            golds += [g] * len(rx.slots(K))
        pick_line = []
        for s in range(0, len(ids), rx.BATCH):
            lp, _ = model.forward(ids[s:s + rx.BATCH], rows=[ids.shape[1] - 1])
            best = np.take_along_axis(lp[:, 0], cands[s:s + rx.BATCH], 1).argmax(1)   # value index
            for j, v in enumerate(best):
                p = s + j
                order = line_of_values(K, rx.slots(K)[slot_of[p]], golds[p])
                pick_line.append(order.index(int(v)))
        pick_line = np.array(pick_line)
        gold_line = np.array([rx.slots(K)[s] for s in slot_of])
        wrong = pick_line != gold_line
        off0 = gold_line != 0
        d = {"n_prompts": int(len(ids)), "acc": float((~wrong).mean()),
             "wrong_share_line0": float((pick_line[wrong & off0] == 0).mean()) if (wrong & off0).any() else None,
             "wrong_share_uniform": 1 / (K - 1),
             "wrong_pick_line_hist_deciles": np.histogram(pick_line[wrong], bins=10, range=(0, K))[0].tolist(),
             "wrong_pick_minus_gold_median": float(np.median(pick_line[wrong] - gold_line[wrong])) if wrong.any() else None}
        res[key] = d
        OUT.write_text(json.dumps(res, indent=1))
        print(key, json.dumps(d), flush=True)


if __name__ == "__main__":
    main()
