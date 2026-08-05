"""Draw the paper's figures and tables from results/results.json (and the saved attention profiles).

  python scripts/make_figures.py      # writes paper/figures/*.png and paper/tables.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
COND = {"base": ("#64748B", "base"), "query_first": ("#22D3EE", "query first"), "calibrated": ("#F472B6", "calibrated")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200})


def main():
    res = json.loads((ROOT / "results" / "results.json").read_text())
    M, Ks, fr = res["models"], [str(k) for k in res["Ks"]], np.array(res["slot_fracs"])
    OUT.mkdir(parents=True, exist_ok=True)

    # Figure 1: accuracy by gold position, per model (columns) and K (rows), three conditions
    fig, axes = plt.subplots(len(Ks), len(M), figsize=(3.6 * len(M), 2.9 * len(Ks)), sharey=True, squeeze=False)
    for i, K in enumerate(Ks):
        for j, (m, d) in enumerate(M.items()):
            ax = axes[i, j]
            for c, (col, lab) in COND.items():
                if c not in d.get(K, {}):
                    continue
                y = np.array(d[K][c]["cand_acc_by_slot"])
                ci = np.array(d[K][c]["cand_acc_by_slot_ci"])
                ax.plot(fr, y, "o-", color=col, label=lab, ms=4)
                ax.fill_between(fr, ci[:, 0], ci[:, 1], color=col, alpha=0.12)
            ax.axhline(1 / int(K), color="#94A3B8", ls=":", lw=1)
            ax.set_title(f"{m}, K={K}", fontsize=9)
            ax.set_ylim(0, 1.02)
            if i == len(Ks) - 1:
                ax.set_xlabel("position of the answer in the list")
            if j == 0:
                ax.set_ylabel("candidate accuracy")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_accuracy_by_position.png")
    plt.close(fig)

    # Figure 2: change in middle and overall accuracy from each fix, at the largest K
    Kh = Ks[-1]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    labels, vals, errs, cols = [], [], [], []
    for m, d in M.items():
        for c in ("query_first", "calibrated"):
            v = d.get(Kh, {}).get(f"{c}_vs_base")
            if v is None:
                continue
            for what in ("middle", "overall"):
                labels.append(f"{m} {COND[c][1]}: {what}")
                vals.append(100 * v[f"{what}_change"])
                ci = v[f"{what}_change_ci"]
                errs.append([100 * (v[f"{what}_change"] - ci[0]), 100 * (ci[1] - v[f"{what}_change"])])
                cols.append(COND[c][0] if what == "middle" else "#CBD5E1")
    if vals:
        ax.barh(range(len(vals)), vals, xerr=np.array(errs).T, color=cols, capsize=2)
        ax.set_yticks(range(len(vals)), labels, fontsize=6.5)
        ax.invert_yaxis()
        ax.axvline(0, color="#0F172A", lw=0.8)
        ax.set_xlabel(f"change vs base, points (K={Kh}, 95% CI)")
        fig.tight_layout()
        fig.savefig(OUT / "fig2_fix_effects.png")
    plt.close(fig)

    # Figure 3: the attention profile the calibration divides by (last layer, mean over heads)
    profs = sorted((ROOT / "results" / "raw").glob(f"*_K{Kh}_profile.npy"))
    if profs:
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        for p in profs:
            b = np.load(p)                                        # (layers, heads, n)
            prof = b.mean((0, 1))
            ax.plot(prof, lw=1, label=p.name.split("_K")[0])
        ax.set_yscale("log")
        ax.set_xlabel("token position")
        ax.set_ylabel("mean attention from last token")
        ax.set_title(f"positional attention profile, mean over layers and heads (K={Kh})", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "fig3_attention_profile.png")
        plt.close(fig)

    # Table
    rows = ["| model | K | condition | first | 1/6 | 1/3 | 1/2 | 2/3 | 5/6 | last | mean | edge − middle [95% CI] |",
            "|---|---:|---|" + "---:|" * 8 + "---|"]
    for m, d in M.items():
        for K in Ks:
            for c in COND:
                if c in d.get(K, {}):
                    x = d[K][c]
                    ci = x["edge_minus_middle_ci"]
                    rows.append(f"| {m} | {K} | {COND[c][1]} | " + " | ".join(f"{100 * a:.0f}" for a in x["cand_acc_by_slot"])
                                + f" | {100 * x['mean_cand_acc']:.1f} | {100 * x['edge_minus_middle']:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] |")
    (ROOT / "paper" / "tables.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
