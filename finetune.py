"""Fine-tune / linear-probe on the labelled sites with the ViCoffee-S2 protocol (as release code/rev_transformer.py).

    python finetune.py --name scratch --init scratch
    python finetune.py --name mae-rand --init runs/pretrain/mae-rand_s{seed}/ckpt.pt
    python finetune.py --name mae-rand-lin --init runs/pretrain/mae-rand_s{seed}/ckpt.pt --freeze
    python finetune.py --name scratch-mon --init scratch --input monthly
    python finetune.py --name presto --init presto --input monthly          (--freeze for the linear probe)
    python finetune.py --name galileo-nano --init galileo-nano --input monthly   (nano / tiny / base)

{seed} in --init is replaced by the fine-tuning seed (pretraining seed s paired with fine-tuning seed s).
One row per (year, method, fold, seed, ratio, site) is appended to runs/ft/<name>.csv (site 'all' = both test
sites pooled); finished runs are skipped. Model weights are kept in runs/models/<name>/ for robustness tests.
"""
import argparse
import csv
import json
import os
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score

from common import (CLEAR, COREG_ORIG, DEV, LABELS, LATLON, OUT, PRESTO_DIR, S2, SPLITS, YEARS, Classifier, Encoder, monthly,
                    norm_stats, year_index)

MID_MONTH = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], np.float32)
COLS = ["year", "method", "fold", "seed", "ratio", "n_train_px", "val_bal_acc", "site", "n_test_px",
        "bal_acc", "f1_coffee", "f1_noncoffee", "oa", "bal_acc_last"]   # last = final-epoch model (sensitivity)


# ---------------- models ----------------
class PrestoCls(nn.Module):
    """Presto (Tseng et al. 2023) default weights on monthly S2 composites; S1/ERA5/SRTM/DW given as masked."""

    def __init__(self, freeze=False):
        super().__init__()
        sys.path.insert(0, str(PRESTO_DIR))
        from single_file_presto import Presto
        m = Presto.construct()
        m.load_state_dict(torch.load(PRESTO_DIR / "data" / "default_model.pt", map_location="cpu"))
        self.ft = m.construct_finetuning_model(num_outputs=2)
        if freeze:
            self.ft.encoder.requires_grad_(False)
        self.freeze = freeze

    def forward(self, x, doy, ok):                          # x (B,12,10) reflectance; doy/ok unused
        B = x.shape[0]
        nd = (x[..., 6] - x[..., 2]) / (x[..., 6] + x[..., 2]).clamp(min=1e-6)
        z = torch.zeros(B, 12, 2, device=x.device)
        inp = torch.cat([z, x, z, z, nd[..., None]], -1)  # S1(2) S2(10) ERA5(2) SRTM(2) NDVI(1)
        mask = torch.zeros_like(inp)
        mask[..., [0, 1, 12, 13, 14, 15]] = 1
        dw = torch.full((B, 12), 9, dtype=torch.long, device=x.device)
        ll = torch.tensor(LATLON, device=x.device).expand(B, 2)
        return self.ft(inp, dynamic_world=dw, latlons=ll, mask=mask, month=0)


GALILEO_DIR = PRESTO_DIR.parent / "galileo"


class GalileoCls(nn.Module):
    """Galileo (Tseng et al. 2025) pretrained encoder (nano/tiny/base) on monthly S2 composites, as in its CropHarvest
    pixel-time-series evaluation: patch size 1, S2 DN normalised with Galileo's pretraining statistics (mean +- 2 std),
    NDVI unnormalised, months 0-11, location = study-area centre; S1/ERA5/TC/VIIRS/SRTM/DW/WC/LandScan masked.
    Embedding = Galileo's average over unmasked tokens; linear head."""

    def __init__(self, size="nano", freeze=False):
        super().__init__()
        sys.path.insert(0, str(GALILEO_DIR))
        import single_file_galileo as G
        folder = GALILEO_DIR / "data" / "models" / size
        self.encoder = G.Encoder.load_from_folder(folder, torch.device("cpu"))
        dim = json.loads((folder / "config.json").read_text())["model"]["encoder"]["embedding_size"]
        self.head = nn.Linear(dim, 2)
        st = json.loads((GALILEO_DIR / "config" / "normalization.json").read_text())[str(len(G.SPACE_TIME_BANDS))]
        idx = [G.SPACE_TIME_BANDS.index(b) for b in G.S2_BANDS]              # same band order as ViCoffee-S2
        mean, std = np.array(st["mean"])[idx], np.array(st["std"])[idx]
        self.register_buffer("shift", torch.tensor(mean - 2 * std, dtype=torch.float32), persistent=False)
        self.register_buffer("div", torch.tensor(4 * std, dtype=torch.float32), persistent=False)
        self.s2_idx, self.ndvi_idx = idx, G.SPACE_TIME_BANDS.index("NDVI")
        self.n_st, self.n_sp, self.n_t, self.n_s = (len(G.SPACE_TIME_BANDS), len(G.SPACE_BANDS), len(G.TIME_BANDS),
                                                    len(G.STATIC_BANDS))
        keys = list(G.SPACE_TIME_BANDS_GROUPS_IDX)
        self.st_groups = [i for i, k in enumerate(keys) if k.startswith("S2") or k == "NDVI"]
        self.n_stg, self.n_spg = len(keys), len(G.SPACE_BAND_GROUPS_IDX)
        self.n_tg, self.n_sg = len(G.TIME_BAND_GROUPS_IDX), len(G.STATIC_BAND_GROUPS_IDX)
        self.loc_group = list(G.STATIC_BAND_GROUPS_IDX).index("location")
        self.loc_idx = [G.STATIC_BANDS.index(b) for b in G.LOCATION_BANDS]
        lat, lon = np.deg2rad(LATLON)
        self.loc = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        if freeze:
            self.encoder.requires_grad_(False)
        self.freeze = freeze

    def forward(self, x, doy, ok):                          # x (B,12,10) reflectance; doy/ok unused
        B, T, dev = x.shape[0], x.shape[1], x.device
        x = x.float()
        s_t_x = torch.zeros(B, 1, 1, T, self.n_st, device=dev)
        s_t_x[..., self.s2_idx] = ((x * 10000 - self.shift) / self.div)[:, None, None]
        s_t_x[..., self.ndvi_idx] = ((x[..., 6] - x[..., 2]) / (x[..., 6] + x[..., 2]).clamp(min=1e-6))[:, None, None]
        s_t_m = torch.ones(B, 1, 1, T, self.n_stg, device=dev)
        s_t_m[..., self.st_groups] = 0
        sp_x, sp_m = torch.zeros(B, 1, 1, self.n_sp, device=dev), torch.ones(B, 1, 1, self.n_spg, device=dev)
        t_x, t_m = torch.zeros(B, T, self.n_t, device=dev), torch.ones(B, T, self.n_tg, device=dev)
        st_x, st_m = torch.zeros(B, self.n_s, device=dev), torch.ones(B, self.n_sg, device=dev)
        st_x[:, self.loc_idx] = torch.tensor(self.loc, dtype=torch.float32, device=dev)
        st_m[:, self.loc_group] = 0
        months = torch.arange(T, device=dev).expand(B, T)
        out = self.encoder(s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months, patch_size=1)
        return self.head(self.encoder.average_tokens(*out[:8]))


def build(init, freeze, seed):
    if init == "presto":
        return PrestoCls(freeze)
    if init.startswith("galileo-"):
        return GalileoCls(init.split("-", 1)[1], freeze)
    enc = Encoder()
    if init != "scratch":
        enc.load_state_dict(torch.load(init.format(seed=seed), map_location="cpu", weights_only=False)["encoder"])
    net = Classifier(enc)
    if freeze:
        net.encoder.requires_grad_(False)
    net.freeze = freeze
    return net


# ---------------- data ----------------
def load_year(year, inp, mu, sd, coreg_orig=False):
    """Per site: model input X, clear mask ok, doy, label (H*W,), block (H*W,).
    coreg_orig: the co-registered dates are replaced by their original (uncorrected) arrays."""
    cache = OUT / "cache" / f"{year}_{inp}{'_orig' if coreg_orig else ''}.npz"
    with h5py.File(S2, "r") as fs, h5py.File(LABELS, "r") as fl, h5py.File(COREG_ORIG, "r") as fo:
        dates = np.array([d.decode() for d in fs["dates"][:]])
        sl, doy = year_index(dates, year)
        months = dates[sl].astype("datetime64[M]").astype(int) % 12 + 1
        yi = YEARS.index(year)
        data = {}
        z = np.load(cache) if cache.exists() else None
        save = {}
        for pid in fs["labeled"]:
            y, blk = fl[pid]["label"][yi].ravel(), fl[pid]["block"][:].ravel()
            if z is not None:
                X, ok = z[pid + "_X"], z[pid + "_ok"]
            else:
                X, S = fs[f"labeled/{pid}/X"][sl], fs[f"labeled/{pid}/SCL"][sl]
                if coreg_orig:
                    di = fo["date_index"][:] - sl.start
                    k = np.where((di >= 0) & (di < X.shape[0]))[0]
                    X[di[k]], S[di[k]] = fo[f"labeled/{pid}/X"][k], fo[f"labeled/{pid}/SCL"][k]
                X = X.astype(np.float32) / 10000                                 # (T,10,H,W)
                T = X.shape[0]
                X = X.reshape(T, 10, -1).transpose(2, 0, 1)                     # (N,T,10)
                ok = np.isin(S, CLEAR).reshape(T, -1).T
                if inp == "monthly":
                    X, _ = monthly(X, ok, months)
                    ok = np.ones(X.shape[:2], bool)
                save[pid + "_X"], save[pid + "_ok"] = X, ok
            data[pid] = [X, ok.copy(), y, blk]
        if z is None:                                     # atomic write: concurrent jobs never see a partial file
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
            np.savez(tmp, **save)
            os.replace(tmp, cache)
    t = doy if inp == "dates" else MID_MONTH
    for pid, d in data.items():
        d[1][~d[1].any(1)] = True                         # pixel without a clear date: use the whole series
    return data, torch.tensor(t, device=DEV)


def gather(data, pids, blocks=None):
    xs, oks, ys, ss = [], [], [], []
    for pid in pids:
        X, ok, y, blk = data[pid]
        m = y != 255
        if blocks is not None:
            m &= np.isin(blk, [int(b.split(":")[1]) for b in blocks if b.startswith(pid + ":")])
        xs.append(X[m]); oks.append(ok[m]); ys.append(y[m]); ss.append(np.full(m.sum(), pid))
    return np.concatenate(xs), np.concatenate(oks), np.concatenate(ys).astype(np.int64), np.concatenate(ss)


@torch.no_grad()
def predict(net, X, ok, doy, pre):
    net.eval()
    out = []
    bs = 1024 if isinstance(net, GalileoCls) else 8192            # Galileo attention over ~73 tokens: smaller chunks
    for i in range(0, len(X), bs):
        x = torch.from_numpy(pre(X[i:i + bs])).float().to(DEV)
        o = torch.from_numpy(ok[i:i + bs]).to(DEV)
        with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
            out.append(net(x, doy.expand(len(x), -1), o).float().argmax(1).cpu())
    return torch.cat(out).numpy()


def metrics(y, p):
    return [balanced_accuracy_score(y, p), f1_score(y, p, pos_label=1, zero_division=0),
            f1_score(y, p, pos_label=0, zero_division=0), float((y == p).mean())]


def train(a, tr, va, doy, seed, pre):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr, oktr, ytr, _ = tr
    net = build(a.init, a.freeze, seed).to(DEV)
    w = torch.tensor(len(ytr) / (2 * np.bincount(ytr, minlength=2)), dtype=torch.float32, device=DEV)
    params = [q for q in net.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps)
    lossf = nn.CrossEntropyLoss(weight=w)
    best, state = -1.0, None
    for ep in range(a.epochs):
        net.train()
        if a.freeze:                                       # frozen encoder: no dropout inside it
            (net.ft.encoder if a.init == "presto" else net.encoder).eval()   # GalileoCls has .encoder too
        for _ in range(a.steps):
            i = rng.integers(0, len(ytr), a.batch)
            x = torch.from_numpy(pre(Xtr[i])).float().to(DEV)
            o = torch.from_numpy(oktr[i]).to(DEV)
            if a.input == "dates":
                o = o & (torch.rand(o.shape, device=DEV) > 0.2)              # drop 20% of clear dates
                o[~o.any(1)] = True
            with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
                logits = net(x, doy.expand(a.batch, -1), o)
            loss = lossf(logits.float(), torch.from_numpy(ytr[i]).to(DEV))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        ba = balanced_accuracy_score(va[2], predict(net, va[0], va[1], doy, pre))
        if ba > best:
            best, state = ba, {k: v.detach().clone() for k, v in net.state_dict().items()}
    last = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best, state, last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", default="scratch")
    p.add_argument("--input", choices=["dates", "monthly"], default="dates")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--years", default="2025")
    p.add_argument("--ratios", default="0.05,0.1,0.5,1.0")
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--coreg-orig", action="store_true", help="train AND test on the uncorrected arrays")
    p.add_argument("--out", default=None, help="default runs/ft/<name>.csv (one file per method: no write races)")
    p.add_argument("--save-models", default="0.05,1.0", help="ratios whose weights are kept")
    a = p.parse_args()
    if (a.init == "presto" or a.init.startswith("galileo-")) and a.input != "monthly":
        raise SystemExit("presto / galileo need --input monthly")

    mu, sd = norm_stats()
    presto = a.init == "presto" or a.init.startswith("galileo-")      # global models take reflectance
    pre = (lambda X: X) if presto else (lambda X: (X - mu) / sd)
    sp = json.loads(SPLITS.read_text())
    out = a.out or str(OUT / "ft" / f"{a.name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(out):
        with open(out, "w", newline="") as fh:
            csv.writer(fh).writerow(COLS)
    # a run counts as done only when all its rows (pooled 'all' + the 2 test sites) were written
    from collections import Counter
    cnt = Counter((r["year"], r["method"], r["fold"], r["seed"], r["ratio"]) for r in csv.DictReader(open(out)))
    done = {k for k, n in cnt.items() if n >= 3}
    mdir = OUT / "models" / a.name
    mdir.mkdir(parents=True, exist_ok=True)
    for year in a.years.split(","):
        data, doy = load_year(year, a.input, mu, sd, a.coreg_orig)
        for fd in [f for f in sp["folds"] if str(f["fold"]) in a.folds.split(",")]:
            te, va = gather(data, fd["test"]), gather(data, fd["val"])
            for s in [int(v) for v in a.seeds.split(",")]:
                for r in a.ratios.split(","):
                    if (year, a.name, str(fd["fold"]), str(s), r) in done:
                        continue
                    t0 = time.time()
                    tr = gather(data, fd["train"], set(sp["subsets"][str(fd["fold"])][str(s)][r]))
                    net, best, state, last = train(a, tr, va, doy, s, pre)
                    pr = predict(net, te[0], te[1], doy, pre)
                    net.load_state_dict(last)
                    pl = predict(net, te[0], te[1], doy, pre)
                    ba = lambda y, p: round(float(balanced_accuracy_score(y, p)), 4)
                    rows = [[year, a.name, fd["fold"], s, r, len(tr[2]), round(best, 4), "all", len(pr),
                             *[round(float(v), 4) for v in metrics(te[2], pr)], ba(te[2], pl)]]
                    for site in fd["test"]:
                        m = te[3] == site
                        rows.append([year, a.name, fd["fold"], s, r, len(tr[2]), round(best, 4), site, int(m.sum()),
                                     *[round(float(v), 4) for v in metrics(te[2][m], pr[m])], ba(te[2][m], pl[m])])
                    if r in a.save_models.split(","):
                        torch.save(state, mdir / f"{year}_f{fd['fold']}_s{s}_r{r}.pt")
                    with open(out, "a", newline="") as fh:
                        csv.writer(fh).writerows(rows)
                    print(a.name, year, fd["fold"], s, r, f"val {best:.4f} test {rows[0][9]:.4f}",
                          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
