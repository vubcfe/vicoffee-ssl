"""Cross-year transfer (post hoc): models fine-tuned on 2025 labels, applied unchanged to the 2023 and
2024 imagery of the same fold's test sites and scored against those years' labels.

    python cross_year_eval.py --methods scratch,mae-rand,mae-span-ps3,presto --ratios 0.05,1.0

Uses the saved weights runs/models/<method>/2025_f<fold>_s<seed>_r<ratio>.pt (the epoch selected on 2025 validation
sites; nothing is re-selected on the target year). Output: runs/xyear/<method>.csv with one row per
(method, test_year, fold, seed, ratio, site) and the pooled 'all' row per fold.
"""
import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from common import DEV, OUT, SPLITS, norm_stats
from finetune import build, gather, load_year, predict

MONTHLY = ("scratch-mon", "presto", "mae-mon", "galileo-")


def spec(meth):
    """architecture to build and input type of a saved method"""
    base = meth.split("@")[0]
    inp = "monthly" if base.startswith(MONTHLY) else "dates"
    if base.startswith("presto"):
        return "presto", inp, True
    if base.startswith("galileo-"):
        return "-".join(base.split("-")[:2]), inp, True
    return "scratch", inp, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", required=True)
    p.add_argument("--ratios", default="0.05,1.0")
    p.add_argument("--years", default="2023,2024")
    a = p.parse_args()
    mu, sd = norm_stats()
    sp = json.loads(SPLITS.read_text())
    outd = OUT / "xyear"
    outd.mkdir(parents=True, exist_ok=True)
    for meth in a.methods.split(","):
        init, inp, raw = spec(meth)
        pre = (lambda X: X) if raw else (lambda X: (X - mu) / sd)
        fn = outd / f"{meth}.csv"
        done = set()
        if fn.exists():
            done = {(r["test_year"], r["fold"], r["seed"], r["ratio"]) for r in csv.DictReader(open(fn))}
        else:
            csv.writer(open(fn, "w", newline="")).writerow(
                ["method", "train_year", "test_year", "fold", "seed", "ratio", "site", "n", "bal_acc"])
        for year in a.years.split(","):
            data, doy = load_year(year, inp, mu, sd)
            for fd in sp["folds"]:
                te = gather(data, fd["test"])
                for s in sp["seeds"]:
                    for r in a.ratios.split(","):
                        if (year, str(fd["fold"]), str(s), r) in done:
                            continue
                        wf = OUT / "models" / meth / f"2025_f{fd['fold']}_s{s}_r{r}.pt"
                        if not wf.exists():
                            continue
                        net = build(init, meth.split("@")[0].endswith("-lin"), s).to(DEV)
                        net.load_state_dict(torch.load(wf, map_location=DEV))
                        pr = predict(net, te[0], te[1], doy, pre)
                        rows = [[meth, 2025, year, fd["fold"], s, r, "all", len(pr),
                                 round(float(balanced_accuracy_score(te[2], pr)), 4)]]
                        for site in fd["test"]:
                            m = te[3] == site
                            rows.append([meth, 2025, year, fd["fold"], s, r, site, int(m.sum()),
                                         round(float(balanced_accuracy_score(te[2][m], pr[m])), 4)])
                        csv.writer(open(fn, "a", newline="")).writerows(rows)
            print(meth, year, "done", flush=True)


if __name__ == "__main__":
    main()
