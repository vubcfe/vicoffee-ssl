"""Supplementary tables (python manuscript/make_supplement.py) -> manuscript/supplement.md

S1  H3 learning-rate sensitivity: every local-MAE lr x Presto lr at 2025, 5% labels (site-paired contrasts)
S2  Alternative selections for H3 (validation tie between mae-span and mae-rand75; 3-pretraining-seed mae-span)
S3  Full robustness degradation contrasts (all pairs x perturbations x label shares)
S4  Secondary years (2023, 2024): mean per-site BA by method and label share
S5  Robustness per seed (keep25, drop_wet, drop_dry, shift2)
S6  Global pretrained encoders (Presto, Galileo, TESSERA): validation / test BA and site-paired contrasts
S7  Cross-year transfer (train 2025 -> test 2023 / 2024)
S8  Validation selection (unrounded)
S9  Boundary vs interior pixels
S10 Sensitivity of H1-H3 (fold level, alternative selection rule, secondary years)
S11 Per-seed results (2025 and cross-year)
S12 Class-wise F1
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.argv = [sys.argv[0], str(ROOT / "runs")]
import analyze  # noqa: E402  (reuses load / site_table / contrast exactly as in analyze.py)

AN = ROOT / "runs" / "analysis"
df = analyze.load()
st = analyze.site_table(df)
vall = df[(df.site == "all") & (df.year == "2025") & (df.ratio == "0.05")].groupby("method").val_bal_acc.mean()


def row(a, b):
    r = analyze.contrast(st, a, b, "2025", "0.05")
    if r is None:
        return None
    return {"A": a, "B": b, "val BA A": vall.get(a), "val BA B": vall.get(b), "diff (pp)": r["mean_diff_pp"],
            "CI lo": r["ci_lo"], "CI hi": r["ci_hi"], "sites A better": r["sites_A_better"],
            "p (one-sided)": r["p_one_sided"], "p sign-flip": r["p_signflip"]}


out = ["# Supplementary material\n"]

lrs = ["", "@lr3e-4", "@lr1e-4"]
s1 = [row(f"{m}{la}", f"presto{lb}") for m in ["mae-span", "mae-span-ps3", "mae-rand75", "mae-rand75-ps3", "mae-rand", "mae-mon", "mae-mon-ps3"]
      for la in lrs for lb in lrs]
s1 = pd.DataFrame([r for r in s1 if r])
out += ["## Table S1. H3 learning-rate sensitivity (2025, 5% labels)\n",
        "Every combination of fine-tuning learning rate (plain name = 1e-3) for the local MAE and Presto. "
        "Validation BA is the mean over folds and seeds; H3 uses the validation-selected lr on "
        "each side.\n", s1.round(4).to_markdown(index=False), ""]

s2 = [row(a, b) for a, b in [("mae-span", "mae-rand75"), ("mae-span-ps3", "mae-span"), ("mae-span-ps3", "scratch"),
                             ("mae-span-ps3", "mae-rand"), ("mae-span-ps3", "mae-cloud"), ("mae-rand75", "scratch"),
                             ("mae-rand75", "mae-rand"),
                             ("mae-rand75-ps3", "mae-rand75"), ("mae-rand75-ps3", "scratch"),
                             ("mae-rand75-ps3", "mae-rand"), ("mae-span-ps3", "mae-rand75-ps3"),
                             ("mae-mon-ps3", "mae-mon"), ("mae-mon-ps3", "scratch-mon"), ("mae-mon-ps3", "presto"),
                             ("mae-rand", "mae-mon-ps3"), ("mae-span-ps3", "mae-mon-ps3")]]
s2 = pd.DataFrame([r for r in s2 if r])
out += ["## Table S2. Alternative selections and pretraining-seed check (2025, 5% labels)\n",
        "`*-ps3` models repeat `mae-span`, `mae-rand75` and `mae-mon` with three pretraining seeds (fine-tuning seed s uses pretraining seed s; "
        "run after the primary results).\n", s2.round(4).to_markdown(index=False), ""]

con = pd.read_csv(AN / "robust_contrast.csv", dtype={"ratio": str})
out += ["## Table S3. Robustness: difference in degradation, A − B (pp; > 0 = A degrades less), 2025\n",
        "Mean over the 10 test sites, 95% site-bootstrap CI, number of sites where A degrades less, two-sided "
        "Wilcoxon p (descriptive, uncorrected).\n",
        con.rename(columns={"drop_diff_pp": "diff (pp)", "sites_A_more_robust": "sites A more robust"})
        .round(3).to_markdown(index=False), ""]

summ = pd.read_csv(AN / "summary_site_mean_ba.csv", dtype={"year": str})
summ = summ[summ.year.isin(["2023", "2024"])].round(1)
out += ["## Table S4. Mean per-site BA (%), secondary years\n", summ.to_markdown(index=False), ""]

rob = []
for m in ["scratch", "mae-rand", "mae-cloud", "mae-span", "mae-span-ps3", "mae-rand75-ps3", "scratch-mon", "mae-mon",
          "mae-mon-ps3", "presto"]:
    if not (ROOT / "runs" / "robust" / f"{m}.csv").exists():
        continue
    d = pd.read_csv(ROOT / "runs" / "robust" / f"{m}.csv")
    d = d[(d.subset == "all") & (d.ratio.astype(float) == 0.05) & (d.site != "all")]
    g = d.groupby(["perturb", "seed"]).bal_acc.mean().unstack("seed") * 100
    for pt in ["keep25", "drop_wet", "drop_dry", "shift2"]:
        rob.append({"method": m, "perturb": pt, **{f"seed {s}": v for s, v in (g.loc[pt] - g.loc["clean"]).items()}})
out += ["## Table S5. Robustness per seed (2025, 5% labels): change in BA vs clean (pp), mean over test sites\n",
        "For `mae-span` all fine-tuning seeds share pretraining seed 0; for `mae-rand`, `mae-cloud` and `mae-span-ps3` "
        "fine-tuning seed s uses pretraining seed s.\n", pd.DataFrame(rob).round(2).to_markdown(index=False), ""]

glob = sorted(m for m in st.index.get_level_values(0).unique()
              if m.split("@")[0].startswith(("presto", "galileo-", "tessera-")) or m in ("mae-span-ps3", "mae-mon-ps3", "scratch", "scratch-mon"))
va = df[(df.site == "all") & (df.year == "2025")].groupby(["method", "ratio"]).val_bal_acc.mean().unstack("ratio") * 100
te = st.xs("2025", level=1) if "2025" in st.index.get_level_values(1) else None
rows6 = []
for m in glob:
    r = {"method": m}
    for q in ["0.05", "0.1", "0.5", "1.0"]:
        ks = [k for k in (q, q.rstrip("0").rstrip("."), str(float(q))) if k in va.columns]
        r[f"val {q}"] = va.loc[m].get(ks[0]) if ks and m in va.index else None
        kt = [k for k in (q, q.rstrip("0").rstrip("."), str(float(q))) if (m, "2025", k) in st.index]
        r[f"test {q}"] = float(st.loc[(m, "2025", kt[0])].mean()) * 100 if kt else None
    rows6.append(r)
s6a = pd.DataFrame(rows6)
pairs6 = [("mae-span-ps3", g) for g in glob if g.startswith(("galileo-", "tessera-", "presto"))]
pairs6 += [("mae-mon-ps3", g) for g in glob if g.startswith(("galileo-", "presto"))]
ps3 = [m for m in vall.index if m.split("@")[0] in ("mae-span-ps3", "mae-rand75-ps3", "mae-mon-ps3")]
loc_sel = max(ps3, key=lambda m: vall[m])                     # validation-selected three-seed local model
glob_sel = max([m for m in vall.index if m.startswith("galileo-")], key=lambda m: vall[m])
tes_sel = max([m for m in vall.index if m.startswith("tessera-")], key=lambda m: vall[m])
pairs6 += [("mae-span-ps3@lr1e-4", "galileo-tiny"), ("mae-span-ps3@lr1e-4", "tessera-mlp"),
           (loc_sel, glob_sel), (loc_sel, tes_sel)]
s6b = pd.DataFrame([r for r in (row(a, b) for a, b in pairs6) if r])
out += ["## Table S6. Global pretrained encoders, 2025\n",
        "(a) Mean validation BA (pooled per fold, mean over folds and seeds) and mean per-site test BA (%) by label "
        "share. Presto and Galileo take monthly composites; TESSERA uses its frozen annual 128-d embedding (S1 + S2) "
        "with a linear or MLP head; `-lin` = frozen encoder with a linear head. Galileo-base was run as a linear probe at "
        "5% only (compute restriction decided before any Galileo result).\n",
        s6a.round(2).to_markdown(index=False), "",
        "(b) Site-paired contrasts at 5% labels (post hoc, not Holm-corrected). The four last rows compare "
        "`mae-span-ps3` at its validation-selected lr (1e-4), and then the validation-selected three-seed local "
        f"model over span / high-ratio random / monthly and all lrs (`{loc_sel}`), with the validation-best "
        f"Galileo (`{glob_sel}`) and the validation-best TESSERA head (`{tes_sel}`).\n",
        s6b.round(4).to_markdown(index=False), ""]

xt = pd.read_csv(AN / "xyear_table.csv", dtype={"test_year": str, "ratio": str})
xc = pd.read_csv(AN / "xyear_contrast.csv", dtype={"test_year": str, "ratio": str})
out += ["## Table S7. Cross-year transfer: models fine-tuned on 2025 labels applied unchanged to 2023 / 2024\n",
        "(a) Mean per-site BA (%) under transfer, the same model on 2025 (source), the in-year model trained on that "
        "year's labels where it exists, and the transfer cost (in-year minus transfer).\n",
        xt.round(2).to_markdown(index=False), "",
        "(b) Site-paired contrasts under transfer: mean, 95% site-bootstrap CI, sites where A is better, two-sided "
        "Wilcoxon p (descriptive).\n", xc.round(3).to_markdown(index=False), ""]

tie = vall.reindex(["mae-rand", "mae-cloud", "mae-span", "mae-rand75"])  # the four base variants
out += ["## Table S8. Validation selection of the best local MAE (2025, 5% labels, lr 1e-3)\n",
        "Selection set: the four base 110-window variants. Unrounded mean validation BA over folds and seeds (pooled validation pixels per fold).\n",
        tie.rename("mean val BA").to_frame().to_markdown(floatfmt=".6f"), "",
        f"Difference mae-span − mae-rand75: {tie['mae-span'] - tie['mae-rand75']:.2e}\n"]
bd = pd.read_csv(AN / "robust_boundary.csv")
out += ["## Table S9. Boundary vs interior pixels (2025, clean test data): mean per-site BA (%)\n",
        "Boundary pixels have a pixel of the other class in their 3 × 3 neighbourhood.\n",
        bd.round(2).to_markdown(index=False), ""]

sens = pd.read_csv(AN / "primary_sensitivity.csv", dtype={"year": str, "ratio": str})
out += ["## Table S10. Sensitivity of the primary hypotheses\n",
        "Fold level: the two test sites of a fold share the same models, so the site differences are averaged per "
        "fold (n = 5; exact sign-flip p, minimum 1/32). Alternative selection rule: the best local MAE chosen by "
        "validation BA over all label shares at the default learning rate. "
        "Secondary years: default learning rate (no learning-rate variants were run in 2023/2024).\n",
        sens.drop(columns=["p_one_sided"]).round(4).to_markdown(index=False), ""]

seedrows = []
for m in ["scratch", "scratch-mon", "presto", "mae-rand", "mae-cloud", "mae-season", "mae-span-ps3", "mae-rand75-ps3",
          "mae-mon-ps3", "data-n14-ps3", "galileo-nano", "galileo-tiny", "tessera-lin"]:
    d = df[(df.method == m) & (df.year == "2025") & (df.ratio == "0.05") & (df.site != "all")]
    if len(d):
        per = d.groupby("seed").bal_acc.mean() * 100
        seedrows.append({"method": m, **{f"seed {k}": v for k, v in per.items()}, "SD": per.std()})
xs = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "runs" / "xyear").glob("*.csv"))])
xs = xs[(xs.site != "all") & (xs.ratio.astype(float) == 0.05)]
xrows = []
for m in ["mae-mon", "mae-mon-ps3", "mae-span", "mae-span-ps3", "mae-rand75-ps3", "data-n14-ps3", "galileo-tiny",
          "tessera-lin"]:
    d = xs[xs.method == m]
    for y, g in d.groupby("test_year"):
        per = g.groupby("seed").bal_acc.mean() * 100
        xrows.append({"method": m, "test year": y, **{f"seed {k}": v for k, v in per.items()}, "SD": per.std()})
out += ["## Table S11. Per-seed balanced accuracy (%), 5% labels, mean over test sites\n",
        "(a) 2025. A seed fixes the label subset and the initialisation; for `-ps3` models and `mae-rand`, `mae-cloud`, "
        "`mae-season` it also fixes the pretraining seed. The SD over seeds is therefore an upper bound on the "
        "pretraining-seed variation; `scratch` shows the part due to the label subset and initialisation alone.\n",
        pd.DataFrame(seedrows).round(2).to_markdown(index=False), "",
        "(b) Cross-year transfer (2025 models applied to 2023 / 2024). `mae-mon` and `mae-span` share one pretraining "
        "run across fine-tuning seeds; their `-ps3` counterparts use three.\n",
        pd.DataFrame(xrows).round(2).to_markdown(index=False), ""]

f1 = df[(df.site == "all") & (df.year == "2025") & df.ratio.isin(["0.05", "1"])]
f1 = f1[f1.method.isin(["scratch", "presto", "mae-rand", "mae-cloud", "mae-span-ps3", "mae-rand75-ps3", "galileo-tiny",
                        "tessera-lin", "rf"])]
f1t = (f1.groupby(["method", "ratio"])[["f1_coffee", "f1_noncoffee", "bal_acc"]].mean() * 100).round(1).reset_index()
out += ["## Table S12. Class-wise F1 (%) and balanced accuracy, 2025, pooled test pixels per fold, mean over folds "
        "and seeds\n", f1t.to_markdown(index=False), ""]

(Path(__file__).parent / "supplement.md").write_text("\n".join(out))
print("\n".join(out)[:4000])
