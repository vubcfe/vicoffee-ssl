"""Cross-year transfer analysis (post hoc, descriptive).  python xyear_analyze.py [runs_dir]

Models fine-tuned on 2025 labels applied to 2023 / 2024. Unit = test site; site value = mean BA over the 3 seeds.
  xyear_table.csv     mean over sites of transfer BA (%) per method x test year x label share, with the in-year BA
                      (model trained on that year's labels) where it exists, and the transfer cost
  xyear_contrast.csv  A - B under transfer, paired over sites: mean, 95% site-bootstrap CI, sites A better,
                      two-sided Wilcoxon p
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "runs"
OUTD = RUNS / "analysis"


def site_means(df, keys):
    s = df[df.site != "all"].copy()
    s["bal_acc"] = pd.to_numeric(s.bal_acc, errors="coerce")
    g = s.groupby(keys + ["site"]).bal_acc
    n = g.count()
    return (g.mean()[n == 3] * 100).unstack("site")


def main():
    xs = pd.concat([pd.read_csv(f, dtype={"ratio": str, "test_year": str}) for f in sorted((RUNS / "xyear").glob("*.csv"))])
    xs["ratio"] = xs.ratio.astype(float).map(lambda r: f"{r:g}")
    xs = xs.drop_duplicates(["method", "test_year", "fold", "seed", "ratio", "site"], keep="last")
    X = site_means(xs, ["method", "test_year", "ratio"])

    ft = pd.concat([pd.read_csv(f, dtype={"ratio": str, "year": str}) for f in sorted((RUNS / "ft").glob("*.csv"))])
    ft["ratio"] = ft.ratio.astype(float).map(lambda r: f"{r:g}")
    ft = ft.drop_duplicates(["year", "method", "fold", "seed", "ratio", "site"], keep="last")
    F = site_means(ft, ["method", "year", "ratio"])

    rows = []
    for (m, y, r), v in X.iterrows():
        row = dict(method=m, test_year=y, ratio=r, transfer_ba=v.mean(), n_sites=int(v.notna().sum()))
        src = F.loc[(m, "2025", r)] if (m, "2025", r) in F.index else None
        row["source_2025_ba"] = src.mean() if src is not None else np.nan
        if (m, y, r) in F.index:
            iy = F.loc[(m, y, r)]
            row["in_year_ba"] = iy.mean()
            row["transfer_cost_pp"] = (iy - v).mean()
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values(["test_year", "ratio", "transfer_ba"])
    tab.to_csv(OUTD / "xyear_table.csv", index=False)

    methods = set(X.index.get_level_values(0))
    best = lambda pref: sorted(m for m in methods if m.startswith(pref))
    pairs = [("mae-span-ps3", "scratch"), ("mae-rand", "scratch"), ("mae-span-ps3", "presto"),
             ("mae-mon-ps3", "scratch-mon"), ("presto", "scratch-mon"), ("mae-mon-ps3", "presto"),
             ("data-n14-ps3", "scratch"), ("data-n14-ps3", "mae-span-ps3"), ("mae-span-ps3", "mae-rand"),
             ("mae-cloud", "mae-rand"), ("mae-rand75-ps3", "scratch"),
             ("mae-span-ps3", "mae-rand75-ps3")]
    pairs += [("mae-span-ps3", g) for g in best("galileo-") + best("tessera-")]
    pairs += [(g, "scratch-mon") for g in best("galileo-")] + [("mae-mon-ps3", g) for g in best("galileo-")]
    pairs += [(t, "scratch") for t in best("tessera-")]
    crow = []
    for a, b in pairs:
        for y in ["2023", "2024"]:
            for r in ["0.05", "1"]:
                if (a, y, r) not in X.index or (b, y, r) not in X.index:
                    continue
                d = (X.loc[(a, y, r)] - X.loc[(b, y, r)]).dropna()
                if len(d) < 10:
                    continue
                bt = np.random.default_rng(zlib.crc32(f"{a}|{b}|{y}|{r}".encode())).choice(d.values, (10000, len(d))).mean(1)
                crow.append(dict(A=a, B=b, test_year=y, ratio=r, n_sites=len(d), diff_pp=d.mean(),
                                 ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5),
                                 sites_A_better=int((d > 0).sum()),
                                 p_two_sided=wilcoxon(d.values).pvalue if np.any(d.values != 0) else 1.0))
    con = pd.DataFrame(crow)
    con.to_csv(OUTD / "xyear_contrast.csv", index=False)
    with open(OUTD / "xyear_report.md", "w") as fh:
        fh.write("# Cross-year transfer (train 2025 -> test 2023 / 2024)\n\n" + tab.round(2).to_markdown(index=False))
        fh.write("\n\n## Contrasts under transfer\n\n" + con.round(3).to_markdown(index=False) + "\n")
    print(open(OUTD / "xyear_report.md").read()[:6000])


if __name__ == "__main__":
    main()
