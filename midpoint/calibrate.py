"""Position-bias calibration of attention at the answer position.

Hsieh et al. ("Found in the Middle", Findings of ACL 2024) model the attention a document receives as
relevance plus a positional bias, and remove the bias measured with a dummy document. This is the token-level
version for one prompt layout: on calibration prompts (same format, other keys and values) record, for every
layer and head, the mean attention b(j) that the last token pays to each position j. At test time the attention
over the list region L is divided by b and renormalised so that L keeps the mass it had:

    a'(j) = a(j) / b(j)^alpha * (sum_{i in L} a(i)) / (sum_{i in L} a(i) / b(i)^alpha)    for j in L
    a'(j) = a(j)                                                                       otherwise

Attention to the header, the query line and the first token (the attention sink) is left alone.
"""
from __future__ import annotations

import numpy as np


def profile(model, prompts_ids: np.ndarray, batch: int = 8) -> np.ndarray:
    """Mean attention of the last token: (layers, heads, n). prompts_ids: (P, n), all the same layout."""
    acc = None
    for s in range(0, len(prompts_ids), batch):
        _, atts = model.forward(prompts_ids[s:s + batch], rows=[prompts_ids.shape[1] - 1])
        a = np.stack([x[:, :, 0] for x in atts], 1).sum(0)          # (layers, heads, n)
        acc = a if acc is None else acc + a
    return acc / len(prompts_ids)


def hook(bias: np.ndarray, region: slice, alpha: float = 1.0, eps: float = 1e-6):
    """Return a forward() hook that recalibrates the last token's attention over `region`."""
    def f(layer, att):                                              # att: (B, H, 1, n)
        a = att.copy()
        w = a[..., region] / np.maximum(bias[layer][None, :, None, region], eps) ** alpha
        mass = a[..., region].sum(-1, keepdims=True)
        a[..., region] = w * mass / np.maximum(w.sum(-1, keepdims=True), eps)
        return a
    return f
