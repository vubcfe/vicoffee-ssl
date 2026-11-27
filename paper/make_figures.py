"""Figures for the manuscript from runs/analysis (python manuscript/make_figures.py)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AN = ROOT / "runs" / "analysis"
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # categorical slots, fixed order
GRAY, TXT, TXT2 = "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType, no Type 3 fonts (IEEE PDF eXpress)
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
                     "savefig.dpi": 300, "legend.frameon": False, "lines.linewidth": 2})

summ = pd.read_csv(AN / "summary_site_mean_ba.csv", dtype={"year": str})
summ = summ.set_index(["method", "year"])
sec = pd.read_csv(AN / "secondary.csv", dtype={"year": str, "ratio": str})
prim = pd.read_csv(AN / "primary.csv", dtype={"year": str, "ratio": str})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---- Fig 2: label efficiency (2025)
ratios = ["0.05", "0.1", "0.5", "1"]
x = [5, 10, 50, 100]
series = [("tessera-lin", "TESSERA + linear (global, S1+S2)", C[5]),
          ("mae-span-ps3", "MAE, span mask (local)", C[0]), ("mae-rand", "MAE, random mask (local)", C[2]),
          ("galileo-tiny", "Galileo-tiny (global)", C[3]), ("scratch", "From scratch", C[1]),
          ("presto", "Presto (global)", C[4]), ("rf", "Random forest", GRAY)]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for m, lab, col in series:
    y = summ.loc[(m, "2025"), ratios].values.astype(float)
    ax.plot(x, y, "-o", color=col, ms=4, label=lab, mec="white", mew=0.8)
ax.set_xscale("log")
ax.set_xticks(x, [f"{v}%" for v in x])
ax.minorticks_off()
ax.set_xlabel("Training labels (share of 90 m blocks)")
ax.set_ylabel("Balanced accuracy (%)")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=6.5, columnspacing=1.0,
          handlelength=1.6)
save(fig, "fig2_label_efficiency")

# ---- Fig 3: forest plot of contrasts, 2025, 5% labels
rows = [("H1", "mae-rand", "scratch", "MAE random − scratch (H1)"),
        ("H3", None, None, "Best MAE − Presto, val-selected lr (H3)"),
        ("", "mae-span", "scratch", "MAE span − scratch"),
        ("", "mae-mon", "scratch-mon", "MAE monthly − scratch monthly"),
        ("", "presto", "scratch-mon", "Presto − scratch monthly"),
        ("H2", "mae-cloud", "mae-rand", "Cloud mask − random mask (H2)"),
        ("", "mae-cloud", "mae-season", "Cloud mask − seasonal control"),
        ("", "mae-span", "mae-rand", "Span mask − random mask"),
        ("", "mae-span", "mae-cloud", "Span mask − cloud mask"),
        ("", "mae-span-ps3", "mae-rand", "Span (3 pretrain seeds) − random"),
        ("", "mae-span-ps3", "mae-span", "Span: 3 seeds − 1 seed"),
        ("", "mae-span-ps3", "mae-rand75-ps3", "Span − 75% random (3 seeds each)"),
        ("", "mae-cloudsame", "mae-rand", "Same-year cloud mask − random"),
        ("", "mae-span-ps3", "galileo-tiny", "Span (3 seeds) − Galileo-tiny"),
        ("", "mae-span-ps3", "galileo-base-lin", "Span (3 seeds) − Galileo-base probe"),
        ("", "mae-span-ps3", "tessera-lin", "Span (3 seeds) − TESSERA linear"),
        ("", "mae-mon-ps3", "galileo-tiny", "MAE monthly (3 seeds) − Galileo-tiny"),
        ("", "data-n14-ps3", "mae-span-ps3", "14 − 110 windows (3 seeds)"),
        ("", "data-near55", "data-far55", "55 nearest − 55 farthest windows"),
        ("", "data-trans", "mae-span", "+ target-site imagery − 110 windows")]
vals = []
for h, a, b, lab in rows:
    if h in ("H1", "H2", "H3"):
        r = prim[prim.H == h].iloc[0]
    else:
        r = sec[(sec.A == a) & (sec.B == b) & (sec.year == "2025") & (sec.ratio == "0.05")]
        if not len(r):
            continue
        r = r.iloc[0]
    vals.append((lab, r.mean_diff_pp, r.ci_lo, r.ci_hi, int(r.sites_A_better)))
fig, ax = plt.subplots(figsize=(7.16, 4.4))
for i, (lab, m, lo, hi, n) in enumerate(vals[::-1]):
    col = C[0] if lo > 0 else (C[1] if hi < 0 else GRAY)
    ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
    ax.plot(m, i, "o", color=col, ms=5, mec="white", mew=0.8)
    ax.text(max(hi, 0) + 0.25, i, f"{m:+.1f} ({n}/10)", va="center", fontsize=6.5, color=TXT2)
ax.axvline(0, color=TXT2, lw=0.8)
ax.set_yticks(range(len(vals)), [v[0] for v in vals[::-1]])
ax.set_xlabel("Difference in balanced accuracy (pp), 95% site-bootstrap CI\n(sites where A is better in brackets)")
ax.grid(axis="y", visible=False)
ax.set_xlim(right=ax.get_xlim()[1] + 1.5)
save(fig, "fig3_contrasts")

# ---- Fig 4: amount and proximity of unlabelled data (2025)
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=False)
for ax, r, title in [(axs[0], "0.05", "5% labels"), (axs[1], "1", "100% labels")]:
    n = [14, 28, 55, 110]
    y = [summ.loc[(m, "2025"), r] for m in ["data-n14", "data-n28", "data-n55", "mae-span"]]
    ax.plot(n, y, "-o", color=C[0], ms=4, mec="white", mew=0.8, label="Random subset (span mask)")
    for m, lab, mk, col in [("data-near55", "55 nearest", "^", C[2]), ("data-far55", "55 farthest", "v", C[3]),
                            ("data-trans", "110 + target sites", "s", C[4])]:
        ax.plot(55 if m != "data-trans" else 120, summ.loc[(m, "2025"), r], mk, color=col, ms=6, mec="white",
                mew=0.8, label=lab)
    ax.plot(14, summ.loc[("data-n14-ps3", "2025"), r], "D", color=C[5], ms=5, mec="white", mew=0.8,
            label="14 windows, 3 seeds")
    s = summ.loc[("scratch", "2025"), r]
    ax.axhline(s, color=C[1], lw=1.2, ls="--")
    ax.text(110, s + 0.08, "from scratch", ha="right", color=TXT2, fontsize=6.5, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([14, 28, 55, 110], ["14", "28", "55", "110"])
    ax.minorticks_off()
    ax.set_title(title, fontsize=8, color=TXT)
    ax.set_xlabel("Unlabelled windows (64 × 64 px)")
axs[0].set_ylabel("Balanced accuracy (%)")
axs[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(1.1, -0.28), fontsize=6.5)
save(fig, "fig4_data_amount")

# ---- Fig 5: robustness, degradation vs clean, 5% labels
drop = pd.read_csv(AN / "robust_drop.csv", dtype={"ratio": str})
perts = [("keep50", "Keep 50%\nof dates"), ("keep25", "Keep 25%\nof dates"), ("drop_wet", "No wet\nseason"),
         ("drop_dry", "No dry\nseason"), ("coreg_orig", "Uncorrected\nco-reg."),
         ("shift05", "Shift\n0.5 px"), ("shift1", "Shift\n1 px"), ("shift2", "Shift\n2 px")]
meths = [("scratch", "From scratch", C[1]), ("mae-rand", "MAE, random mask", C[2]),
         ("mae-span-ps3", "MAE, span mask (3 pretrain seeds)", C[0]), ("presto", "Presto (global)", C[4])]
fig, ax = plt.subplots(figsize=(7.16, 2.6))
w = 0.2
for j, (m, lab, col) in enumerate(meths):
    d = drop[(drop.method == m) & (drop.ratio == "0.05")].set_index("perturb")
    xs = np.arange(len(perts)) + (j - 1.5) * w
    y = [d.loc[p, "drop_pp"] for p, _ in perts]
    lo = [d.loc[p, "drop_pp"] - d.loc[p, "ci_lo"] for p, _ in perts]
    hi = [d.loc[p, "ci_hi"] - d.loc[p, "drop_pp"] for p, _ in perts]
    ax.bar(xs, y, w * 0.9, color=col, label=lab, edgecolor="white", linewidth=0.5)
    ax.errorbar(xs, y, yerr=[lo, hi], fmt="none", ecolor=TXT2, elinewidth=0.7, capsize=0)
ax.axhline(0, color=TXT2, lw=0.8)
ax.set_xticks(range(len(perts)), [p[1] for p in perts], fontsize=6.8)
ax.set_ylabel("Change in BA vs clean (pp)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7)
save(fig, "fig5_robustness")
# ---- Fig 6: cross-year transfer, 5% labels
xt = pd.read_csv(AN / "xyear_table.csv", dtype={"test_year": str, "ratio": str})
xt = xt[xt.ratio == "0.05"]
ms = [("scratch", "From scratch"), ("presto", "Presto (global)"), ("mae-rand", "MAE, random 45%"),
      ("mae-rand75-ps3", "MAE, random 75%"), ("galileo-tiny", "Galileo-tiny (global)"),
      ("mae-span-ps3", "MAE, span"), ("tessera-lin", "TESSERA + linear (global)")]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for i, (m, lab) in enumerate(ms[::-1]):
    d = xt[xt.method == m].set_index("test_year")
    src = d.source_2025_ba.iloc[0]
    v = [src, d.loc["2023", "transfer_ba"], d.loc["2024", "transfer_ba"]]
    ax.plot([min(v), max(v)], [i, i], color="#d0d0d0", lw=1.5, zorder=1)
    for val, mk, col, lb in zip(v, ["o", "s", "^"], [TXT2, C[0], C[1]], ["2025 (trained)", "→ 2023", "→ 2024"]):
        ax.plot(val, i, mk, color=col, ms=5, mec="white", mew=0.6, zorder=2, label=lb if i == 0 else None)
ax.set_yticks(range(len(ms)), [m[1] for m in ms[::-1]])
ax.set_xlabel("Balanced accuracy (%), 2025 models, 5% labels")
ax.grid(axis="y", visible=False)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.35, -0.2), fontsize=7, columnspacing=1.0)
save(fig, "fig6_cross_year")
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
