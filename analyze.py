"""Primary and secondary analysis.  python analyze.py [runs_dir]  -> <runs>/analysis/

Unit = test site (10 sites, each tested in exactly one fold). Per (method, year, ratio, site): mean BA over seeds.
Contrast A - B: paired over sites; one-sided Wilcoxon signed-rank (A > B); 95% bootstrap CI of the mean difference
(10 000 resamples of sites). Primary family (2025, 5%, full fine-tuning) Holm-corrected. Supported iff
p_holm < 0.05 and mean difference >= 1.0 pp.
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
SESOI = 1.0
LOCAL_FT = ["mae-rand", "mae-cloud", "mae-span", "mae-rand75"]


def load():
    df = pd.concat([pd.read_csv(f, dtype={"ratio": str, "year": str}) for f in sorted((RUNS / "ft").glob("*.csv"))])
    df["ratio"] = df["ratio"].astype(float).map(lambda r: f"{r:g}")
    for c in ["val_bal_acc", "bal_acc", "f1_coffee", "f1_noncoffee", "oa", "bal_acc_last"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")        # header-only files of running jobs give object dtype
    df = df.drop_duplicates(["year", "method", "fold", "seed", "ratio", "site"], keep="last")
    return df


def site_table(df):
    s = df[df.site != "all"]
    g = s.groupby(["method", "year", "ratio", "site"]).bal_acc
    n = g.count()
    if (n != 3).any():                       # per-site value = mean over the 3 seeds; flag incomplete cells
        bad = n[n != 3]
        print(f"WARNING: {len(bad)} (method, year, ratio, site) cells without exactly 3 seeds; excluded:")
        print(bad.reset_index().groupby(["method", "year", "ratio"]).size().to_string())
    return g.mean()[n == 3].unstack("site")


def boot_rng(*key):
    """Bootstrap RNG seeded by the contrast itself, so a CI does not depend on which contrasts ran before it."""
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def contrast(st, a, b, year, ratio):
    try:
        x, y = st.loc[(a, year, ratio)], st.loc[(b, year, ratio)]
    except KeyError:
        return None
    d = (x - y).dropna() * 100
    if len(d) < 10:
        return None
    boot = boot_rng(a, b, year, ratio).choice(d.values, (10000, len(d))).mean(1)
    p = wilcoxon(d.values, alternative="greater").pvalue if np.any(d.values != 0) else 1.0
    signs = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T     # all 2^n sign patterns
    p_perm = float(((signs * d.values).mean(1) >= d.mean() - 1e-12).mean())
    return dict(A=a, B=b, year=year, ratio=ratio, n_sites=len(d), mean_diff_pp=d.mean(), median_diff_pp=d.median(),
                ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), sites_A_better=int((d > 0).sum()),
                p_one_sided=p, p_signflip=p_perm)


def contrast_fold(st, a, b, year, ratio, site_fold):
    """A - B with the fold as the unit: the two test sites of a fold are averaged (n = 5 folds)."""
    x, y = st.loc[(a, year, ratio)], st.loc[(b, year, ratio)]
    d = ((x - y).dropna() * 100).groupby(site_fold).mean()
    boot = boot_rng("fold", a, b, year, ratio).choice(d.values, (10000, len(d))).mean(1)
    signs = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T
    return dict(A=a, B=b, year=year, ratio=ratio, n_sites=len(d), mean_diff_pp=d.mean(), median_diff_pp=d.median(),
                ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), sites_A_better=int((d > 0).sum()),
                p_one_sided=np.nan, p_signflip=float(((signs * d.values).mean(1) >= d.mean() - 1e-12).mean()))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    df = load()
    st = site_table(df)
    methods = sorted(df.method.unique())
    have = lambda m: m in methods

    # ---- summary: mean over sites of the seed-averaged per-site BA; also pooled 'all' BA mean over fold x seed
    summ = st.mean(axis=1).unstack("ratio").round(4) * 100
    pooled = df[df.site == "all"].groupby(["method", "year", "ratio"]).bal_acc.agg(["mean", "std", "count"])
    summ.to_csv(OUTD / "summary_site_mean_ba.csv")
    pooled.to_csv(OUTD / "summary_pooled_ba.csv")

    # ---- best local MAE by validation BA (2025, 5% labels, base variants), never by test
    vall = df[(df.site == "all") & (df.year == "2025") & (df.ratio == "0.05")].groupby("method").val_bal_acc.mean()
    val = vall[vall.index.isin(LOCAL_FT)]
    best = val.idxmax() if len(val) else None

    def lr_pick(m):
        """H3: each side uses its val-selected lr from {1e-3 (plain name), 3e-4, 1e-4}."""
        cands = [c for c in [m, f"{m}@lr3e-4", f"{m}@lr1e-4"] if c in vall.index]
        return max(cands, key=lambda c: vall[c]) if cands else m

    # ---- primary family
    prim = []
    h3a, h3b = (lr_pick(best) if best else None), lr_pick("presto")
    for h, a, b in [("H1", "mae-rand", "scratch"), ("H2", "mae-cloud", "mae-rand"), ("H3", h3a, h3b)]:
        r = contrast(st, a, b, "2025", "0.05") if a and have(a) and have(b) else None
        if r:
            prim.append(dict(H=h, **r))
    prim = pd.DataFrame(prim)
    if len(prim):
        prim["p_holm"] = holm(prim.p_one_sided)
        prim["supported"] = (prim.p_holm < 0.05) & (prim.mean_diff_pp >= SESOI)
    prim.to_csv(OUTD / "primary.csv", index=False)

    # ---- sensitivity: the two test sites of a fold share models, so also test at the fold level (n = 5);
    #      H3 under an alternative selection rule (best local MAE by validation BA over all label shares, default lr);
    #      H1-H3 in the secondary years (default lr; no lr variants were run there)
    site_fold = df[df.site != "all"].groupby("site").fold.first()
    vall_all = df[(df.site == "all") & (df.year == "2025")].groupby("method").val_bal_acc.mean()
    best_all = vall_all[vall_all.index.isin(LOCAL_FT)].idxmax()
    sens = []
    for h, a, b in [("H1", "mae-rand", "scratch"), ("H2", "mae-cloud", "mae-rand"), ("H3", h3a, h3b)]:
        sens.append(dict(analysis="fold-level (n=5)", H=h, **contrast_fold(st, a, b, "2025", "0.05", site_fold)))
    sens.append(dict(analysis=f"alternative selection rule (all label shares, lr 1e-3): {best_all}", H="H3",
                     **contrast(st, best_all, "presto", "2025", "0.05")))
    for y in ["2023", "2024"]:
        for h, a, b in [("H1", "mae-rand", "scratch"), ("H2", "mae-cloud", "mae-rand"), ("H3", best, "presto")]:
            r = contrast(st, a, b, y, "0.05")
            if r:
                sens.append(dict(analysis=f"secondary year {y} (lr 1e-3)", H=h, **r))
    pd.DataFrame(sens).to_csv(OUTD / "primary_sensitivity.csv", index=False)

    # ---- secondary contrasts (descriptive)
    pairs = [("mae-rand", "scratch"), ("mae-cloud", "scratch"), ("mae-cloud", "mae-rand"), ("mae-span", "mae-rand"),
             ("mae-cloud", "mae-span"), ("mae-rand75", "mae-rand"), ("presto", "scratch-mon"),
             ("scratch", "scratch-mon"), ("mae-rand", "presto"), ("mae-cloud", "presto"), ("scratch", "rf"),
             ("mae-rand", "rf"), ("mae-cloud", "rf"), ("mae-rand-lin", "presto-lin"), ("mae-cloud-lin", "mae-rand-lin"),
             ("mae-cloud", "mae-season"), ("mae-season", "mae-rand"), ("mae-cloudsame", "mae-rand"),
             ("mae-mon", "scratch-mon"), ("mae-mon", "presto"), ("mae-rand", "mae-mon"),
             ("scratch-orig", "scratch"), ("mae-rand-orig", "mae-rand"), ("mae-cloud-orig", "mae-cloud"),
             ("data-near55", "data-far55"), ("data-trans", "data-n55"), ("data-n14", "scratch"), ("mae-span", "mae-cloud"),
             ("mae-span-ps3", "mae-span"), ("mae-span-ps3", "scratch"), ("mae-span-ps3", "mae-rand"),   # three pretraining seeds
             ("mae-span-ps3", "mae-cloud"), ("mae-span-ps3", "presto"),
             ("mae-rand75-ps3", "mae-rand75"), ("mae-rand75-ps3", "scratch"), ("mae-rand75-ps3", "mae-rand"),
             ("mae-rand75-ps3", "presto"), ("mae-span-ps3", "mae-rand75-ps3"),
             ("mae-mon-ps3", "mae-mon"), ("mae-mon-ps3", "scratch-mon"), ("mae-mon-ps3", "presto"),
             ("mae-rand", "mae-mon-ps3"),
             ("data-n14-ps3", "scratch"), ("data-n14-ps3", "mae-span-ps3"), ("data-n14-ps3", "data-n14")]   # 14 windows, three seeds
    if best:
        pairs += [(best, "scratch"), (best, "presto")]
    glob_m = [m for m in methods if m.split("@")[0].startswith(("galileo-", "tessera-"))]          # global encoders
    for g in sorted(glob_m):
        pairs += [("mae-span-ps3", g), ("mae-span", g), (g, "scratch"), (g, "presto")]
        if not g.startswith("tessera-"):
            pairs += [(g, "scratch-mon"), ("mae-mon-ps3", g)]
    for m in methods:
        if m.startswith("data-"):
            pairs.append((m, best or "mae-rand"))
    sec = []
    for a, b in dict.fromkeys(pairs):
        if not (have(a) and have(b)):
            continue
        for year in ["2025", "2023", "2024"]:
            for ratio in ["0.05", "0.1", "0.5", "1"]:
                r = contrast(st, a, b, year, ratio)
                if r:
                    sec.append(r)
    sec = pd.DataFrame(sec)
    sec.to_csv(OUTD / "secondary.csv", index=False)

    with open(OUTD / "report.md", "w") as fh:
        fh.write(f"# Analysis ({len(df)} rows, methods: {', '.join(methods)})\n\n")
        fh.write(f"Best local MAE by mean val BA (2025, 5%): **{best}**; H3 uses {h3a} vs {h3b} "
                 f"(val-selected lr)\n\n{vall.round(4).to_markdown()}\n\n")
        fh.write("## Primary family (2025, 5% labels)\n\n")
        fh.write((prim.round(4).to_markdown(index=False) if len(prim) else "(not available yet)") + "\n\n")
        fh.write("## Mean per-site BA (%), by year and label ratio\n\n" + summ.to_markdown() + "\n\n")
        if len(sec):
            fh.write("## Secondary contrasts (descriptive)\n\n" + sec.round(3).to_markdown(index=False) + "\n")
    print(open(OUTD / "report.md").read()[:6000])


if __name__ == "__main__":
    main()
