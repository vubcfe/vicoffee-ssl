"""Robustness of saved models: test-time perturbations of the test sites, year 2025.

    python robust_eval.py --methods scratch,scratch-mon,presto,mae-rand,mae-cloud --ratios 0.05,1.0

Perturbations (fixed random draws, identical for every model):
  clean | keep50 / keep25 (keep a random 50/25% of each pixel's clear dates) | drop_wet (no clear date May-Oct) |
  drop_dry (no clear date Nov-Apr) | coreg_orig (the co-registered dates replaced by their original, uncorrected
  arrays) | shift05 / shift1 / shift2 (every date shifted by an independent random integer offset per axis,
  round(N(0, sigma)) pixels, sigma = 0.5 / 1 / 2 px; edge padding).
Monthly-input models get composites recomputed from the perturbed dates.
Output rows: method, fold, seed, ratio, perturb, site, subset (all / boundary / interior), n, bal_acc
-> runs/robust/<method>.csv.  boundary = labelled pixel with a pixel of the other class in its 3x3 neighbourhood.
"""
import argparse
import csv
import json
import zlib

import h5py
import numpy as np
import torch
from scipy.ndimage import maximum_filter, minimum_filter
from sklearn.metrics import balanced_accuracy_score

from common import CLEAR, COREG_ORIG, DEV, LABELS, OUT, S2, SPLITS, YEARS, monthly, norm_stats, year_index
from finetune import MID_MONTH, build, predict

YEAR = "2025"
PERTS = ["clean", "keep50", "keep25", "drop_wet", "drop_dry", "coreg_orig", "shift05", "shift1", "shift2"]
INPUT = {"scratch-mon": "monthly", "presto": "monthly", "presto-lin": "monthly", "mae-mon": "monthly", "mae-mon-ps3": "monthly"}


def shift_stack(X, S, sigma, rng):
    """X (T,10,H,W), S (T,H,W): independent integer shift per date, edge padding."""
    T, _, H, W = X.shape
    pad = int(np.ceil(4 * sigma)) + 1
    Xo, So = np.empty_like(X), np.empty_like(S)
    for t in range(T):
        dy, dx = np.clip(np.round(rng.normal(0, sigma, 2)).astype(int), -pad, pad)
        xp = np.pad(X[t], ((0, 0), (pad, pad), (pad, pad)), mode="edge")
        sp = np.pad(S[t], ((pad, pad), (pad, pad)), mode="edge")
        Xo[t] = xp[:, pad + dy:pad + dy + H, pad + dx:pad + dx + W]
        So[t] = sp[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
    return Xo, So


def site_inputs(fs, fo, pid, sl, months, pert):
    X, S = fs[f"labeled/{pid}/X"][sl], fs[f"labeled/{pid}/SCL"][sl]
    rng = np.random.default_rng(zlib.crc32(f"{pid}-{pert}".encode()))      # same draw for every model
    if pert == "coreg_orig":
        di = fo["date_index"][:] - sl.start
        k = (di >= 0) & (di < X.shape[0])
        X, S = X.copy(), S.copy()
        X[di[k]] = fo[f"labeled/{pid}/X"][np.where(k)[0]]
        S[di[k]] = fo[f"labeled/{pid}/SCL"][np.where(k)[0]]
    if pert.startswith("shift"):
        X, S = shift_stack(X, S, {"shift05": 0.5, "shift1": 1.0, "shift2": 2.0}[pert], rng)
    T = X.shape[0]
    Xp = (X.astype(np.float32) / 10000).reshape(T, 10, -1).transpose(2, 0, 1)
    ok = np.isin(S, CLEAR).reshape(T, -1).T
    if pert in ("keep50", "keep25"):
        ok &= rng.random(ok.shape) < (0.5 if pert == "keep50" else 0.25)
    wet = (months >= 5) & (months <= 10)
    allowed = ~wet if pert == "drop_wet" else wet if pert == "drop_dry" else np.ones(T, bool)
    ok &= allowed[None]
    return Xp, ok, allowed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", required=True)
    p.add_argument("--ratios", default="0.05,1.0")
    p.add_argument("--perts", default=",".join(PERTS))
    a = p.parse_args()
    mu, sd = norm_stats()
    sp = json.loads(SPLITS.read_text())
    outd = OUT / "robust"
    outd.mkdir(parents=True, exist_ok=True)
    yi = YEARS.index(YEAR)
    with h5py.File(S2, "r") as fs, h5py.File(COREG_ORIG, "r") as fo, h5py.File(LABELS, "r") as fl:
        dates = np.array([d.decode() for d in fs["dates"][:]])
        sl, doy = year_index(dates, YEAR)
        months = dates[sl].astype("datetime64[M]").astype(int) % 12 + 1
        lab, bnd = {}, {}
        for pid in fl:
            L = fl[pid]["label"][yi]
            c = np.where(L == 255, 0, L).astype(np.uint8)                   # boundary between 0 and 1 only
            n1 = np.where(L == 255, 1, L).astype(np.uint8)
            bnd[pid] = ((maximum_filter(c, 3) == 1) & (L == 0) | (minimum_filter(n1, 3) == 0) & (L == 1)).ravel()
            lab[pid] = L.ravel()
        for meth in a.methods.split(","):
            inp = INPUT.get(meth, "dates")
            presto = meth.startswith("presto")
            pre = (lambda X: X) if presto else (lambda X: (X - mu) / sd)
            t = torch.tensor(doy if inp == "dates" else MID_MONTH, device=DEV)
            fn = outd / f"{meth}.csv"
            done = set()
            if fn.exists():
                done = {(r["fold"], r["seed"], r["ratio"], r["perturb"]) for r in csv.DictReader(open(fn))}
            else:
                csv.writer(open(fn, "w", newline="")).writerow(
                    ["method", "fold", "seed", "ratio", "perturb", "site", "subset", "n", "bal_acc", "frac_fallback"])
            for pert in a.perts.split(","):
                cache = {}
                for fd in sp["folds"]:
                    for pid in fd["test"]:
                        X, ok, allowed = site_inputs(fs, fo, pid, sl, months, pert)
                        if inp == "monthly":
                            X, _ = monthly(X, ok, months)
                            ok = np.ones(X.shape[:2], bool)
                        # pixel left without a clear date: as in training, use every date, but never a dropped season
                        fb = ~ok.any(1)
                        ok[fb] = allowed if inp == "dates" else True
                        m = lab[pid] != 255
                        cache[pid] = (X[m], ok[m], lab[pid][m].astype(int), bnd[pid][m], fb[m])
                    for s in sp["seeds"]:
                        for r in a.ratios.split(","):
                            if (str(fd["fold"]), str(s), r, pert) in done:
                                continue
                            wf = OUT / "models" / meth / f"{YEAR}_f{fd['fold']}_s{s}_r{r}.pt"
                            if not wf.exists():
                                continue
                            net = build("presto" if presto else "scratch", meth.endswith("-lin"), s).to(DEV)
                            net.load_state_dict(torch.load(wf, map_location=DEV))
                            rows = []
                            for pid in fd["test"]:
                                X, ok, y, b, fb = cache[pid]
                                pr = predict(net, X, ok, t, pre)
                                for sub, mm in [("all", slice(None)), ("boundary", b), ("interior", ~b)]:
                                    rows.append([meth, fd["fold"], s, r, pert, pid, sub, int(np.size(y[mm])),
                                                 round(float(balanced_accuracy_score(y[mm], pr[mm])), 4),
                                                 round(float(fb[mm].mean()), 4)])
                            csv.writer(open(fn, "a", newline="")).writerows(rows)
                print(meth, pert, "done", flush=True)


if __name__ == "__main__":
    main()
