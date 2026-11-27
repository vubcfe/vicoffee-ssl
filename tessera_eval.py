"""TESSERA v1.1 embeddings (frozen, S1+S2, global) with a trained head, ViCoffee-S2 protocol.

    python tessera_eval.py --head lin|mlp   ->  runs/ft/tessera-<head>.csv  and  runs/xyear/tessera-<head>.csv

TESSERA embeddings are annual, per pixel (128-d), fetched by tessera_fetch.py. Heads: linear, or MLP (128-256-2,
GELU, dropout 0.1). Training follows finetune.py: same folds / nested subsets / seeds, class-weighted CE,
AdamW one-cycle lr 1e-3, 30 epochs x 100 steps, batch 512, epoch selected on validation BA. Inputs standardised with
the training pixels' mean / std. Cross-year: the 2025 head is applied to the 2023 / 2024 embeddings of the test sites.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

from common import DATA, DEV, LABELS, OUT, SPLITS, YEARS
from finetune import COLS, metrics

EMB = Path(os.environ.get("TESSERA_DIR", Path(__file__).parent / "data" / "tessera"))


def load(year):
    data = {}
    with h5py.File(LABELS, "r") as fl:
        for pid in fl:
            z = np.load(EMB / f"site_{pid}_{year}.npz")
            X = np.nan_to_num(z["emb"].astype(np.float32)).reshape(-1, 128)
            y = fl[pid]["label"][YEARS.index(str(year))].ravel()
            data[pid] = (X, y, fl[pid]["block"][:].ravel())
    return data


def gather(data, pids, blocks=None):
    xs, ys, ss = [], [], []
    for pid in pids:
        X, y, blk = data[pid]
        m = y != 255
        if blocks is not None:
            m &= np.isin(blk, [int(b.split(":")[1]) for b in blocks if b.startswith(pid + ":")])
        xs.append(X[m]); ys.append(y[m]); ss.append(np.full(m.sum(), pid))
    return np.concatenate(xs), np.concatenate(ys).astype(np.int64), np.concatenate(ss)


def head(kind):
    if kind == "lin":
        return nn.Linear(128, 2)
    return nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 2))


@torch.no_grad()
def predict(net, X):
    net.eval()
    return torch.cat([net(torch.from_numpy(X[i:i + 65536]).to(DEV)).argmax(1).cpu()
                      for i in range(0, len(X), 65536)]).numpy()


def train(kind, Xtr, ytr, Xva, yva, seed, epochs=30, steps=100, batch=512, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = head(kind).to(DEV)
    w = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt, yt = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(ytr).to(DEV)
    best, state = -1.0, None
    for _ in range(epochs):
        net.train()
        for _ in range(steps):
            i = torch.from_numpy(rng.integers(0, len(ytr), batch)).to(DEV)
            loss = lossf(net(Xt[i]), yt[i])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        ba = balanced_accuracy_score(yva, predict(net, Xva))
        if ba > best:
            best, state = ba, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", choices=["lin", "mlp"], default="lin")
    p.add_argument("--years", default="2025,2023,2024")
    p.add_argument("--ratios", default="0.05,0.1,0.5,1.0")
    a = p.parse_args()
    name = f"tessera-{a.head}"
    sp = json.loads(SPLITS.read_text())
    out, xout = OUT / "ft" / f"{name}.csv", OUT / "xyear" / f"{name}.csv"
    for f, cols in [(out, COLS), (xout, ["method", "train_year", "test_year", "fold", "seed", "ratio", "site", "n",
                                         "bal_acc"])]:
        os.makedirs(f.parent, exist_ok=True)
        csv.writer(open(f, "w", newline="")).writerow(cols)
    other = {y: load(y) for y in ["2023", "2024"]}
    for year in a.years.split(","):
        data = load(year)
        for fd in sp["folds"]:
            te, va = gather(data, fd["test"]), gather(data, fd["val"])
            for s in sp["seeds"]:
                for r in a.ratios.split(","):
                    tr = gather(data, fd["train"], set(sp["subsets"][str(fd["fold"])][str(s)][r]))
                    mu, sd = tr[0].mean(0), tr[0].std(0) + 1e-6
                    z = lambda X: ((X - mu) / sd).astype(np.float32)
                    net, best = train(a.head, z(tr[0]), tr[1], z(va[0]), va[1], s)
                    pr = predict(net, z(te[0]))
                    rows = [[year, name, fd["fold"], s, r, len(tr[1]), round(best, 4), "all", len(pr),
                             *[round(float(v), 4) for v in metrics(te[1], pr)], ""]]
                    for site in fd["test"]:
                        m = te[2] == site
                        rows.append([year, name, fd["fold"], s, r, len(tr[1]), round(best, 4), site, int(m.sum()),
                                     *[round(float(v), 4) for v in metrics(te[1][m], pr[m])], ""])
                    csv.writer(open(out, "a", newline="")).writerows(rows)
                    if year == "2025" and r in ("0.05", "1.0"):
                        for ty, od in other.items():
                            tt = gather(od, fd["test"])
                            pt = predict(net, z(tt[0]))
                            xr = [[name, 2025, ty, fd["fold"], s, r, "all", len(pt),
                                   round(float(balanced_accuracy_score(tt[1], pt)), 4)]]
                            for site in fd["test"]:
                                m = tt[2] == site
                                xr.append([name, 2025, ty, fd["fold"], s, r, site, int(m.sum()),
                                           round(float(balanced_accuracy_score(tt[1][m], pt[m])), 4)])
                            csv.writer(open(xout, "a", newline="")).writerows(xr)
                    print(name, year, fd["fold"], s, r, f"val {best:.4f} test {rows[0][9]:.4f}", flush=True)


if __name__ == "__main__":
    main()
