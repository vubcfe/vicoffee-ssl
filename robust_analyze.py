"""Robustness analysis (descriptive).  python robust_analyze.py [runs_dir] -> <runs>/analysis/robust_*

Unit = test site; per (method, ratio, perturb, subset, site) mean BA over the 3 seeds.
  robust_table.csv     mean over sites of BA (%) per method x perturb (subset all), per ratio
  robust_drop.csv      degradation (perturbed - clean, pp), mean over sites, with 95% site-bootstrap CI
  robust_contrast.csv  degradation of A minus degradation of B, paired over sites (two-sided Wilcoxon, bootstrap CI)
  robust_coreg2x2.csv  train corrected/uncorrected (m vs m-orig) x test corrected/uncorrected (clean vs coreg_orig)
  robust_boundary.csv  boundary vs interior BA per method (clean)
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "runs"
OUTD = RUNS / "analysis"
OUTD.mkdir(parents=True, exist_ok=True)
def boot_ci(d, *key):
    """bootstrap CI with an RNG seeded by the contrast key (independent of evaluation order)"""
    b = np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode())).choice(d, (10000, len(d))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    df = pd.concat([pd.read_csv(f) for f in sorted((RUNS / "robust").glob("*.csv"))])
    df["ratio"] = df["ratio"].astype(float).map(lambda r: f"{r:g}")
    df = df.drop_duplicates(["method", "fold", "seed", "ratio", "perturb", "site", "subset"], keep="last")
    g = df.groupby(["method", "ratio", "perturb", "subset", "site"])
    n = g.bal_acc.count()
    st = g.bal_acc.mean()[n == 3] * 100                      # site value = mean over the 3 seeds
    fb = g.frac_fallback.mean()[n == 3]
    if (n != 3).any():
        print(f"WARNING: {(n != 3).sum()} cells without 3 seeds excluded")
    S = st.unstack("site")                                   # rows (method, ratio, perturb, subset)

    allv = S.xs("all", level="subset")
    table = allv.mean(1).unstack("perturb").round(2)
    table.to_csv(OUTD / "robust_table.csv")

    rows, drops = [], {}
    for (m, r, p), v in allv.iterrows():
        if p == "clean" or (m, r, "clean") not in allv.index:
            continue
        d = (v - allv.loc[(m, r, "clean")]).dropna()
        drops[(m, r, p)] = d
        lo, hi = boot_ci(d.values, "drop", m, r, p)
        rows.append(dict(method=m, ratio=r, perturb=p, n_sites=len(d), drop_pp=d.mean(), ci_lo=lo, ci_hi=hi,
                         frac_fallback=fb.xs((m, r, p, "all"), level=["method", "ratio", "perturb", "subset"]).mean()))
    drop = pd.DataFrame(rows)
    drop.to_csv(OUTD / "robust_drop.csv", index=False)

    pairs = [("mae-rand", "scratch"), ("mae-cloud", "scratch"), ("mae-span", "scratch"), ("mae-cloud", "mae-rand"),
             ("mae-cloud", "mae-season"), ("mae-span", "mae-rand"), ("presto", "scratch-mon"),
             ("mae-mon", "scratch-mon"), ("scratch", "scratch-mon"), ("mae-rand", "mae-mon"),
             ("mae-span-ps3", "scratch"), ("mae-span-ps3", "mae-rand"), ("mae-span-ps3", "mae-span"),   # three pretraining seeds
             ("mae-rand75-ps3", "scratch"), ("mae-mon-ps3", "scratch-mon"), ("mae-mon-ps3", "mae-mon")]
    crow = []
    for a, b in pairs:
        for (m, r, p), da in drops.items():
            if m != a or (b, r, p) not in drops:
                continue
            d = (da - drops[(b, r, p)]).dropna()
            if len(d) < 10:
                continue
            lo, hi = boot_ci(d.values, "contrast", a, b, r, p)
            pv = wilcoxon(d.values).pvalue if np.any(d.values != 0) else 1.0
            crow.append(dict(A=a, B=b, ratio=r, perturb=p, n_sites=len(d), drop_diff_pp=d.mean(), ci_lo=lo, ci_hi=hi,
                             sites_A_more_robust=int((d > 0).sum()), p_two_sided=pv))
    con = pd.DataFrame(crow)
    con.to_csv(OUTD / "robust_contrast.csv", index=False)

    crows = []
    for m in ["scratch", "mae-rand", "mae-cloud"]:
        for r in ["0.05", "1"]:
            for tr, mm in [("corrected", m), ("uncorrected", f"{m}-orig")]:
                for te, p in [("corrected", "clean"), ("uncorrected", "coreg_orig")]:
                    for sub in ["all", "boundary", "interior"]:
                        k = (mm, r, p, sub)
                        if k in S.index:
                            crows.append(dict(method=m, ratio=r, train=tr, test=te, subset=sub, ba=S.loc[k].mean(),
                                              n_sites=int(S.loc[k].notna().sum())))
    pd.DataFrame(crows).to_csv(OUTD / "robust_coreg2x2.csv", index=False)

    brow = []
    for (m, r), _ in allv.xs("clean", level="perturb").iterrows():
        try:
            b, i = S.loc[(m, r, "clean", "boundary")], S.loc[(m, r, "clean", "interior")]
        except KeyError:
            continue
        brow.append(dict(method=m, ratio=r, boundary=b.mean(), interior=i.mean(), gap=(i - b).mean()))
    pd.DataFrame(brow).to_csv(OUTD / "robust_boundary.csv", index=False)

    with open(OUTD / "robust_report.md", "w") as fh:
        fh.write("# Robustness (2025 test sites)\n\n## Mean per-site BA (%), subset all\n\n" + table.to_markdown())
        fh.write("\n\n## Degradation vs clean (pp)\n\n" + drop.round(3).to_markdown(index=False))
        if len(con):
            fh.write("\n\n## Degradation contrasts (A - B; > 0 = A degrades less)\n\n"
                     + con.round(3).to_markdown(index=False))
        fh.write("\n\n## Co-registration 2x2\n\n" + pd.DataFrame(crows).round(2).to_markdown(index=False))
        fh.write("\n\n## Boundary vs interior (clean)\n\n" + pd.DataFrame(brow).round(2).to_markdown(index=False) + "\n")
    print(open(OUTD / "robust_report.md").read()[:5000])


if __name__ == "__main__":
    main()
