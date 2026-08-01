import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from midpoint import calibrate, task  # noqa: E402
from midpoint.gpt2 import GPT2  # noqa: E402


def tiny_model(seed=0, L=2, H=2, C=8, V=11, T=32):
    r = np.random.default_rng(seed)
    w = {"wte/weight": r.normal(size=(V, C)).astype(np.float32), "wpe/embeddings": r.normal(size=(T, C)).astype(np.float32),
         "ln_f/gamma": np.ones(C, np.float32), "ln_f/beta": np.zeros(C, np.float32)}
    for i in range(L):
        p = f"h_._{i}/"
        for k, shp in [("attn/c_attn/weight", (C, 3 * C)), ("attn/c_proj/weight", (C, C)),
                       ("mlp/c_fc/weight", (C, 4 * C)), ("mlp/c_proj/weight", (4 * C, C))]:
            w[p + k] = (r.normal(size=shp) * 0.3).astype(np.float32)
            w[p + k.replace("weight", "bias")] = np.zeros((1, shp[1]), np.float32)
        for k in ("ln_1", "ln_2"):
            w[p + k + "/gamma"], w[p + k + "/beta"] = np.ones(C, np.float32), np.zeros(C, np.float32)
    return GPT2(w, {"n_layer": L, "n_head": H, "n_embd": C, "n_positions": T})


def test_forward_is_causal_and_normalised():
    m = tiny_model()
    a = np.array([[1, 2, 3, 4, 5, 6]])
    b = a.copy()
    b[0, 5] = 9
    la, atts = m.forward(a)
    lb, _ = m.forward(b)
    assert np.allclose(la[0, :5], lb[0, :5], atol=1e-5)
    assert np.allclose(np.exp(la).sum(-1), 1, atol=1e-4)
    for x in atts:
        assert np.allclose(x.sum(-1), 1, atol=1e-5)
        assert np.allclose(np.triu(x[0, 0], 1), 0)


def test_identity_hook_changes_nothing():
    m = tiny_model()
    ids = np.array([[1, 2, 3, 4, 5, 6, 7]])
    l0, _ = m.forward(ids, rows=[6])
    l1, _ = m.forward(ids, rows=[6], hook=lambda layer, att: att)
    assert np.allclose(l0, l1)


def test_calibration_hook_keeps_mass_and_flat_bias_is_identity():
    r = np.random.default_rng(1)
    att = r.dirichlet(np.ones(10), size=(2, 3, 1))                  # (B, H, 1, n)
    region = slice(2, 8)
    flat = np.full((1, 3, 10), 0.1)
    assert np.allclose(calibrate.hook(flat, region)(0, att), att)
    bias = r.uniform(0.01, 1, size=(1, 3, 10))
    out = calibrate.hook(bias, region)(0, att)
    assert np.allclose(out.sum(-1), 1)
    assert np.allclose(out[..., region].sum(-1), att[..., region].sum(-1))
    assert np.allclose(out[..., :2], att[..., :2]) and np.allclose(out[..., 8:], att[..., 8:])
    # the position with the largest bias loses share relative to the others
    j = 2 + int(bias[0, 0, region].argmax())
    assert out[0, 0, 0, j] / out[0, 0, 0, region].sum() <= att[0, 0, 0, j] / att[0, 0, 0, region].sum() + 1e-12


def test_prompt_moves_only_the_gold_pair():
    keys, vals = ["alpha", "bravo", "charlie", "delta"], [101, 202, 303, 404]
    for slot in range(4):
        text, ans = task.prompt(keys, vals, 2, slot)
        lines = [ln for ln in text.split("\n") if ": " in ln and ln.split(": ")[1].isdigit()]
        assert lines[slot] == "charlie: 303"
        assert [ln for ln in lines if not ln.startswith("charlie")] == ["alpha: 101", "bravo: 202", "delta: 404"]
        assert text.endswith("charlie:") and ans == " 303"
    assert "We will ask for the code of charlie." in task.prompt(keys, vals, 2, 0, query_first=True)[0]


def test_slots_span_the_list():
    import run_experiments as R
    assert R.slots(50) == [0, 8, 16, 24, 33, 41, 49]
    assert R.slots(150)[0] == 0 and R.slots(150)[-1] == 149
