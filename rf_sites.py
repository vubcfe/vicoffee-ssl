"""Published RF baseline (release code/rev_baselines.py: monthly medians of 10 bands + NDVI, 300 trees, balanced)
re-run with per-site test metrics, same output format as finetune.py -> runs/ft/rf.csv"""
import csv
import json
import os
import sys

import h5py
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from common import CLEAR, LABELS, OUT, S2, SPLITS, YEARS, year_index
from finetune import COLS, metrics

sys.path.insert(0, os.environ.get("VICOFFEE_CODE", str(S2.parent.parent / "code")))
from rev_baselines import monthly as monthly_feat          # noqa: E402  (exact published feature code)


def main():
    sp = json.loads(SPLITS.read_text())
    out = OUT / "ft" / "rf.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        csv.writer(open(out, "w", newline="")).writerow(COLS)
    done = {(r["year"], r["fold"], r["seed"], r["ratio"]) for r in csv.DictReader(open(out))}
    with h5py.File(S2, "r") as fs, h5py.File(LABELS, "r") as fl:
        dates = np.array([d.decode() for d in fs["dates"][:]])
        for yi, yr in enumerate(YEARS):
            sl, _ = year_index(dates, yr)
            months = np.array([int(d[5:7]) for d in dates[sl]])
            feat, lab, blk = {}, {}, {}
            for pid in sorted(fl.keys()):
                feat[pid] = monthly_feat(fs[f"labeled/{pid}/X"][sl], fs[f"labeled/{pid}/SCL"][sl], months)
                lab[pid], blk[pid] = fl[pid]["label"][yi].ravel(), fl[pid]["block"][:].ravel()
            for fd in sp["folds"]:
                mte = {p: lab[p] != 255 for p in fd["test"]}
                Fte = np.concatenate([feat[p][mte[p]] for p in fd["test"]])
                yte = np.concatenate([lab[p][mte[p]] for p in fd["test"]]).astype(int)
                ste = np.concatenate([np.full(mte[p].sum(), p) for p in fd["test"]])
                for s in sp["seeds"]:
                    for r in sp["ratios"]:
                        r = str(r)
                        if (yr, str(fd["fold"]), str(s), r) in done:
                            continue
                        ch = set(sp["subsets"][str(fd["fold"])][str(s)][r])
                        idx = {p: np.isin(blk[p], [int(b.split(":")[1]) for b in ch if b.startswith(p + ":")])
                               & (lab[p] != 255) for p in fd["train"]}
                        Ftr = np.concatenate([feat[p][idx[p]] for p in fd["train"]])
                        ytr = np.concatenate([lab[p][idx[p]] for p in fd["train"]]).astype(int)
                        rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=16, random_state=s)
                        pr = rf.fit(Ftr, ytr).predict(Fte)
                        rows = [[yr, "rf", fd["fold"], s, r, len(ytr), "", "all", len(pr),
                                 *[round(float(v), 4) for v in metrics(yte, pr)]]]
                        for site in fd["test"]:
                            m = ste == site
                            rows.append([yr, "rf", fd["fold"], s, r, len(ytr), "", site, int(m.sum()),
                                         *[round(float(v), 4) for v in metrics(yte[m], pr[m])]])
                        csv.writer(open(out, "a", newline="")).writerows(rows)
                        print("rf", yr, fd["fold"], s, r, rows[0][9], flush=True)


if __name__ == "__main__":
    main()
