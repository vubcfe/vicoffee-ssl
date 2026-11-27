"""Masked-autoencoder pretraining of the pixel time-series encoder on ViCoffee-S2 unlabelled data.

    python pretrain_mae.py --tag mae-rand_s0 --mask rand --ratio 0.45 --seed 0
    python pretrain_mae.py --tag mae-cloud_s0 --mask cloud --seed 0
    python pretrain_mae.py --tag data-near --mask <best> --windows near55
    python pretrain_mae.py --tag data-trans --mask <best> --trans

A sample is the series of one pixel in one year. Tokens are clear dates (SCL 4-7). Masked clear dates are
reconstructed (MSE on normalised bands). Windows 110-119 are never trained on (reconstruction monitoring).
--windows: all | n14 | n28 | n55 (random subsets of windows 0-109, seed 0) | near55 | far55 (by distance to the
nearest labelled site, window_site_distance.csv). --trans adds the unlabelled imagery of the 10 labelled sites.
"""
import argparse
import csv
import json
import time

import h5py
import numpy as np
import pandas as pd
import torch

from common import (CLEAR, DEV, MAE, OUT, S2, VAL_WINDOWS, WIN_DIST, YEARS, Encoder, mask_cloud, mask_random,
                    mask_span, monthly_fast, norm_stats, year_index)

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--mask", choices=["rand", "span", "cloud", "cloudsame", "season"], default="rand")
p.add_argument("--input", choices=["dates", "monthly"], default="dates")
p.add_argument("--ratio", type=float, default=0.45)
p.add_argument("--windows", default="all")
p.add_argument("--trans", action="store_true")
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--min-clear", type=int, default=6)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--subset-seed", type=int, default=0, help="which random window subset for --windows nK")
a = p.parse_args()

out = OUT / "pretrain" / a.tag
out.mkdir(parents=True, exist_ok=True)
if (out / "ckpt.pt").exists():
    raise SystemExit(f"{out / 'ckpt.pt'} exists")
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)

# ---- which windows ----
train_cand = [w for w in range(120) if w not in VAL_WINDOWS]
if a.windows == "all":
    wins = train_cand
elif a.windows in ("near55", "far55"):
    dist = pd.read_csv(WIN_DIST).set_index("window").min(axis=1).loc[train_cand].sort_values()
    wins = sorted(dist.index[:55].tolist() if a.windows == "near55" else dist.index[-55:].tolist())
elif a.windows[0] == "n" and a.windows[1:].isdigit():
    wins = sorted(np.random.default_rng(a.subset_seed).permutation(train_cand)[:int(a.windows[1:])].tolist())
else:
    raise SystemExit("bad --windows")

# ---- load pixels into a pool: (N, 226, 10) int16 and (N, 226) bool, on the GPU ----
t0 = time.time()
with h5py.File(S2, "r") as f:
    dates = np.array([d.decode() for d in f["dates"][:]])
    U = f["unlabeled"]

    def win_pixels(ws):
        xs, cs = [], []
        for k in ws:
            x = U["X"][k]                                              # (226, 10, 64, 64)
            xs.append(np.minimum(x, 32767).astype(np.int16).transpose(2, 3, 0, 1).reshape(-1, len(dates), 10))
            cs.append(np.isin(U["SCL"][k], CLEAR).transpose(1, 2, 0).reshape(-1, len(dates)))
        return np.concatenate(xs), np.concatenate(cs)

    Xtr, Ctr = win_pixels(wins)
    Xva, Cva = win_pixels(VAL_WINDOWS)
    if a.trans:
        xs, cs = [Xtr], [Ctr]
        for pid in f["labeled"]:
            x = f[f"labeled/{pid}/X"][:]
            T, B, H, W = x.shape
            xs.append(np.minimum(x, 32767).astype(np.int16).transpose(2, 3, 0, 1).reshape(-1, T, B))
            cs.append(np.isin(f[f"labeled/{pid}/SCL"][:], CLEAR).transpose(1, 2, 0).reshape(-1, T))
        Xtr, Ctr = np.concatenate(xs), np.concatenate(cs)
print(f"{a.tag}: {len(wins)} windows{' + 10 sites' if a.trans else ''}, {len(Xtr)} train pixels, "
      f"loaded in {time.time() - t0:.0f}s", flush=True)

mu, sd = norm_stats()                       # one fixed normalisation for every method
mu_t, sd_t = torch.tensor(mu, device=DEV), torch.tensor(sd, device=DEV)

info = {y: year_index(dates, y) for y in YEARS}
if a.input == "monthly":
    # replace every pixel's three yearly series by gap-filled monthly composites: pool (N, 36, 10), all "clear"
    if a.mask != "rand":
        raise SystemExit("monthly input supports --mask rand only")
    MID = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], np.float32)

    t1 = time.time()
    Xtr = np.concatenate([monthly_fast(Xtr[:, info[y][0]].astype(np.float32) / 10000, Ctr[:, info[y][0]],
                                       dates[info[y][0]].astype("datetime64[M]").astype(int) % 12 + 1)
                          for y in YEARS], 1)
    Xva = np.concatenate([monthly_fast(Xva[:, info[y][0]].astype(np.float32) / 10000, Cva[:, info[y][0]],
                                       dates[info[y][0]].astype("datetime64[M]").astype(int) % 12 + 1)
                          for y in YEARS], 1)
    Xtr = np.round(np.clip(Xtr, 0, 3.2767) * 10000).astype(np.int16)
    Xva = np.round(np.clip(Xva, 0, 3.2767) * 10000).astype(np.int16)
    Ctr, Cva = np.ones(Xtr.shape[:2], bool), np.ones(Xva.shape[:2], bool)
    info = {y: (slice(12 * k, 12 * k + 12), MID) for k, y in enumerate(YEARS)}
    print(f"monthly composites in {time.time() - t1:.0f}s", flush=True)
# for cloud masking: nearest date (by day of year) of every other year
near = {(y, o): torch.tensor(np.abs(info[y][1][:, None] - info[o][1][None, :]).argmin(1) + info[o][0].start,
                             device=DEV) for y in YEARS for o in YEARS}
ok_pix = {y: torch.from_numpy(np.nonzero(Ctr[:, info[y][0]].sum(1) >= a.min_clear)[0]).to(DEV) for y in YEARS}
Xg, Cg = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(Ctr).to(DEV)
del Xtr, Ctr


def get(X, C, y, idx):
    sl = info[y][0]
    x = X[idx, sl].float() / 10000
    return (x - mu_t) / sd_t, C[idx, sl], torch.tensor(info[y][1], device=DEV).expand(len(idx), -1)


# season control: independent per-date masking with the same per-date marginal as `cloud`
# (P(masked | clear) at date t = cloud frequency of the donor dates of the other years)
pc = {y: torch.stack([1 - Cg[:, near[(y, o)]].float().mean(0) for o in YEARS if o != y]).mean(0) for y in YEARS}


def make(cl, y):
    if a.mask == "rand":
        return mask_random(cl, a.ratio)
    if a.mask == "span":
        return mask_span(cl, a.ratio)
    if a.mask == "season":
        from common import keep_one_visible
        return keep_one_visible(cl, cl & (torch.rand(cl.shape, device=DEV) < pc[y][None]))
    if a.mask == "cloudsame":
        donor = torch.randint(0, len(Cg), (len(cl),), device=DEV)
        return mask_cloud(cl, Cg[donor][:, info[y][0]])
    other = [o for o in YEARS if o != y]
    o = other[rng.integers(0, 2)]
    donor = torch.randint(0, len(Cg), (len(cl),), device=DEV)
    return mask_cloud(cl, Cg[donor][:, near[(y, o)]])


enc = Encoder().to(DEV)
model = MAE(enc).to(DEV)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.05)
warm = min(1000, a.steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, a.steps - warm))))

# fixed held-out evaluation: 4096 val-window pixels per year, a fixed RANDOM 45% mask (same for every variant,
# so reconstruction errors are comparable across masking strategies)
g = torch.Generator(device=DEV).manual_seed(123)
Xv, Cv = torch.from_numpy(Xva).to(DEV), torch.from_numpy(Cva).to(DEV)
val = {}
for y in YEARS:
    idx = torch.from_numpy(np.random.default_rng(1).choice(len(Xva), 4096, replace=False)).to(DEV)
    x, cl, doy = get(Xv, Cv, y, idx)
    m = cl & (torch.rand(cl.shape, device=DEV, generator=g) < 0.45)
    m[~(cl & ~m).any(1)] = False
    val[y] = (x, cl, doy, m)
del Xv, Cv


@torch.no_grad()
def evaluate():
    model.eval()
    r = {}
    for y, (x, cl, doy, m) in val.items():
        with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
            pred = model(x, doy, cl, m)
        r[y] = ((pred.float() - x) ** 2).mean(-1)[m].mean().item()
    model.train()
    return r


log = open(out / "log.csv", "w", newline="")
lw = csv.writer(log)
lw.writerow(["step", "lr", "train_loss", "mask_share"] + [f"val_{y}" for y in YEARS])
t0, run, share = time.time(), [], []
for step in range(1, a.steps + 1):
    y = YEARS[rng.integers(0, 3)]
    idx = ok_pix[y][torch.randint(0, len(ok_pix[y]), (a.batch,), device=DEV)]
    x, cl, doy = get(Xg, Cg, y, idx)
    m = make(cl, y)
    with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
        pred = model(x, doy, cl, m)
    loss = ((pred.float() - x) ** 2).mean(-1)[m].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    run.append(loss.item())
    share.append((m.sum() / cl.sum()).item())
    if step % 1000 == 0 or step == a.steps:
        v = evaluate()
        lw.writerow([step, f"{sched.get_last_lr()[0]:.2e}", round(float(np.mean(run)), 5),
                     round(float(np.mean(share)), 4)] + [round(v[y], 5) for y in YEARS])
        log.flush()
        print(f"{a.tag} step {step:6d} train {np.mean(run):.4f} mask {np.mean(share):.3f} val "
              + " ".join(f"{y}:{v[y]:.4f}" for y in YEARS) + f" ({time.time() - t0:.0f}s)", flush=True)
        run, share = [], []

torch.save({"encoder": enc.state_dict(), "mae": model.state_dict(), "mu": mu, "sd": sd, "args": vars(a),
            "windows": wins}, out / "ckpt.pt")
json.dump({"args": vars(a), "windows": wins, "final_val": evaluate(), "seconds": time.time() - t0},
          open(out / "done.json", "w"), indent=1)
print("saved", out / "ckpt.pt")
