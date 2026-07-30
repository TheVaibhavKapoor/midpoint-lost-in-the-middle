"""GPT-2 in numpy: a full-sequence causal forward pass, with a hook on the attention of the last token.

Weights are the original checkpoints from the legacy model mirror (no framework needed).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

MIRROR = "https://s3.amazonaws.com/models.huggingface.co/bert"
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "models"


def _fetch(name: str) -> Path:
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(f"{MIRROR}/{name}", timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(path)
    return path


def load(size: str = "gpt2"):
    """Return (GPT2, tokenizer). size: gpt2, gpt2-medium, gpt2-large or gpt2-xl."""
    import h5py
    from tokenizers import ByteLevelBPETokenizer
    cfg = json.loads(_fetch(f"{size}-config.json").read_text())
    w = {}
    with h5py.File(_fetch(f"{size}-tf_model.h5"), "r") as f:
        f.visititems(lambda n, o: w.__setitem__(n.split("/transformer/", 1)[1].replace(":0", ""), np.array(o, np.float32))
                     if isinstance(o, h5py.Dataset) and "/transformer/" in n else None)
    tok = ByteLevelBPETokenizer(str(_fetch("gpt2-vocab.json")), str(_fetch("gpt2-merges.txt")))
    return GPT2(w, cfg), tok


def _ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(np.float32(0.7978845608028654) * (x + np.float32(0.044715) * (x * x * x))))


class GPT2:
    def __init__(self, w: dict, cfg: dict):
        self.w, self.cfg = w, cfg
        self.L, self.H, self.C = cfg["n_layer"], cfg["n_head"], cfg["n_embd"]
        self.D = self.C // self.H
        self.T = cfg["n_positions"]

    def _layer(self, i):
        p = f"h_._{i}/"
        g = lambda k: self.w[p + k]  # noqa: E731
        return (g("ln_1/gamma"), g("ln_1/beta"), g("attn/c_attn/weight"), g("attn/c_attn/bias")[0],
                g("attn/c_proj/weight"), g("attn/c_proj/bias")[0], g("ln_2/gamma"), g("ln_2/beta"),
                g("mlp/c_fc/weight"), g("mlp/c_fc/bias")[0], g("mlp/c_proj/weight"), g("mlp/c_proj/bias")[0])

    def forward(self, ids, rows=None, hook=None):
        """Causal forward pass over a batch of equal-length sequences.

        ids:  (B, n) int token ids.
        rows: positions whose next-token log-probs to return (default: all).
        hook: optional f(layer, att) -> att, applied to the attention weights of the rows in `rows`
              (att has shape (B, H, len(rows), n) and each row sums to 1 over the causal past).
        Returns (log-probs (B, len(rows), V), attention of `rows` per layer: list of (B, H, len(rows), n)).
        """
        ids = np.asarray(ids)
        B, n = ids.shape
        rows = np.arange(n) if rows is None else np.asarray(rows)
        x = self.w["wte/weight"][ids] + self.w["wpe/embeddings"][:n]
        mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)
        atts = []
        for i in range(self.L):
            g1, b1, wa, ba, wp, bp, g2, b2, wf, bf, wo, bo = self._layer(i)
            h = _ln(x, g1, b1) @ wa + ba
            q, k, v = (h[..., j * self.C:(j + 1) * self.C].reshape(B, n, self.H, self.D).transpose(0, 2, 1, 3) for j in range(3))
            s = q @ k.transpose(0, 1, 3, 2) / np.float32(np.sqrt(self.D)) + mask
            s = s - s.max(-1, keepdims=True)
            a = np.exp(s)
            a /= a.sum(-1, keepdims=True)
            if hook is not None:
                a[:, :, rows] = hook(i, a[:, :, rows])
            atts.append(a[:, :, rows].copy())
            o = (a @ v).transpose(0, 2, 1, 3).reshape(B, n, self.C)
            x = x + o @ wp + bp
            x = x + _gelu(_ln(x, g2, b2) @ wf + bf) @ wo + bo
        f = _ln(x[:, rows], self.w["ln_f/gamma"], self.w["ln_f/beta"])
        lg = f @ self.w["wte/weight"].T
        lg = lg - lg.max(-1, keepdims=True)
        return lg - np.log(np.exp(lg).sum(-1, keepdims=True)), atts
