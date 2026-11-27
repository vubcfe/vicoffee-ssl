"""Shared pieces: paths, encoder (same as the released transformer baseline), MAE, masking, monthly composites."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("VICOFFEE_DATA", ROOT / "data"))   # ViCoffee-S2 v3 data/ folder (doi:10.17632/x72bs74bg6.3)
S2, LABELS, SPLITS = DATA / "s2_10m_2023_2025.h5", DATA / "labels_10m.h5", DATA / "splits.json"
COREG_ORIG = DATA / "s2_10m_coreg_original.h5"
WIN_DIST = DATA / "window_site_distance.csv"
OUT = Path(os.environ.get("VICOFFEE_RUNS", ROOT / "runs"))
PRESTO_DIR = Path(os.environ.get("PRESTO_DIR", ROOT / "external" / "presto"))
YEARS = ["2023", "2024", "2025"]
CLEAR = (4, 5, 6, 7)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
VAL_WINDOWS = list(range(110, 120))          # held out from every pretraining set (reconstruction monitoring)
LATLON = (14.53, 107.93)                     # study-area centre, used only by Presto


def year_index(dates, year):
    """Contiguous slice of one year and its day of year (float32)."""
    idx = np.where(np.char.startswith(dates, year))[0]
    doy = (dates[idx].astype("datetime64[D]") - np.datetime64(year + "-01-01")).astype(np.float32)
    return slice(idx[0], idx[-1] + 1), doy


def sinusoid(doy, d):
    i = torch.arange(0, d, 2, device=doy.device)
    a = doy[..., None] / (1000 ** (i / d))
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class Encoder(nn.Module):
    """Per-date tokens (10 bands) + sinusoidal day-of-year encoding -> transformer. Same as rev_transformer.Net."""

    def __init__(self, d=64, layers=3, heads=4, drop=0.1):
        super().__init__()
        self.d = d
        self.emb = nn.Linear(10, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True), layers,
                                         enable_nested_tensor=False)

    def forward(self, x, doy, ok):                      # x (B,T,10), doy (B,T), ok (B,T) bool: token is attended
        return self.enc(self.emb(x) + sinusoid(doy, self.d), src_key_padding_mask=~ok)


class Classifier(nn.Module):
    def __init__(self, enc, n_cls=2):
        super().__init__()
        self.encoder, self.head = enc, nn.Linear(enc.d, n_cls)

    def forward(self, x, doy, ok):
        h = self.encoder(x, doy, ok)
        w = ok[..., None].float()
        return self.head((h * w).sum(1) / w.sum(1).clamp(min=1))


class MAE(nn.Module):
    """Encoder sees visible clear dates only; a light decoder reconstructs the masked clear dates."""

    def __init__(self, enc, d_dec=64, dec_layers=1, heads=4):
        super().__init__()
        self.encoder = enc
        self.proj = nn.Linear(enc.d, d_dec)
        self.mask_token = nn.Parameter(torch.zeros(d_dec))
        self.dec = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_dec, heads, 4 * d_dec, 0.0, batch_first=True),
                                         dec_layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_dec, 10)
        self.d_dec = d_dec
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, x, doy, clear, masked):
        vis = clear & ~masked
        h = self.proj(self.encoder(x, doy, vis))
        h = torch.where(masked[..., None], self.mask_token.expand_as(h), h) + sinusoid(doy, self.d_dec)
        return self.out(self.dec(h, src_key_padding_mask=~clear))


# ---------------- masking strategies (all operate on the clear dates only) ----------------
def keep_one_visible(clear, masked):
    """A sequence whose clear dates would all be masked is left unmasked (it then adds nothing to the loss).
    With >= 6 clear dates this affects ~1% of sequences at ratio 0.45; identical rule for every mask variant."""
    none_vis = ~(clear & ~masked).any(1)
    masked[none_vis] = False
    return masked


def mask_random(clear, ratio):
    return keep_one_visible(clear, clear & (torch.rand(clear.shape, device=clear.device) < ratio))


def mask_span(clear, ratio, mean_len=4.0):
    """Contiguous runs of clear dates (geometric length, mean `mean_len` clear dates); each run masked w.p. ratio."""
    brk = (torch.rand(clear.shape, device=clear.device) < 1.0 / mean_len) & clear
    seg = torch.cumsum(brk.long(), 1)                                 # segment id per date
    u = torch.rand(clear.shape[0], clear.shape[1] + 1, device=clear.device)
    return keep_one_visible(clear, clear & (torch.gather(u, 1, seg) < ratio))


def mask_cloud(clear, borrowed_clear):
    """Mask the clear dates that are NOT clear in a borrowed real SCL pattern (other pixel, other year)."""
    return keep_one_visible(clear, clear & ~borrowed_clear)


def norm_stats():
    """Per-band mean/std of clear observations of 20 000 random pixel-dates of windows 0-109; one fixed set of
    statistics for every method (cached in runs/norm.npz)."""
    fn = OUT / "norm.npz"
    if fn.exists():
        z = np.load(fn)
        return z["mu"], z["sd"]
    import h5py
    rng = np.random.default_rng(0)
    wins = [w for w in range(120) if w not in VAL_WINDOWS]
    vals = []
    with h5py.File(S2, "r") as f:
        for k in wins:
            X, S = f["unlabeled/X"][k], f["unlabeled/SCL"][k]           # (226,10,64,64), (226,64,64)
            t, r, c = rng.integers(0, X.shape[0], 2000), rng.integers(0, 64, 2000), rng.integers(0, 64, 2000)
            ok = np.isin(S[t, r, c], CLEAR)
            vals.append(X[t, :, r, c][ok].astype(np.float32) / 10000)
    v = np.concatenate(vals)
    mu, sd = v.mean(0).astype(np.float32), v.std(0).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"norm.{os.getpid()}.tmp.npz"
    np.savez(tmp, mu=mu, sd=sd)
    os.replace(tmp, fn)
    return mu, sd


def monthly_fast(X, ok, months, chunk=20000):
    """Vectorised equivalent of monthly() for large pixel pools: (N,T,10) -> (N,12,10) float32."""
    import warnings
    N = X.shape[0]
    out = np.empty((N, 12, 10), np.float32)
    idx = np.arange(36)
    for s in range(0, N, chunk):
        x = X[s:s + chunk].astype(np.float32)
        o = ok[s:s + chunk]
        v = np.where(o[..., None], x, np.nan)
        comp = np.full((len(x), 12, 10), np.nan, np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for m in range(12):
                sel = months == m + 1
                if sel.any():
                    comp[:, m] = np.nanmedian(v[:, sel], 1)
        have = ~np.isnan(comp[..., 0])                                  # (n,12)
        h3 = np.tile(have, 3)                                           # (n,36)
        prev = np.maximum.accumulate(np.where(h3, idx, -1), 1)
        nxt = np.minimum.accumulate(np.where(h3, idx, 99)[:, ::-1], 1)[:, ::-1]
        c3 = np.concatenate([comp] * 3, 1)                              # (n,36,10)
        pos = np.arange(12, 24)
        p, q = prev[:, pos], nxt[:, pos]                                # (n,12)
        valid = (p >= 0) & (q < 99)
        p, q = np.clip(p, 0, 35), np.clip(q, 0, 35)
        vp = np.take_along_axis(c3, p[..., None].repeat(10, 2), 1)
        vq = np.take_along_axis(c3, q[..., None].repeat(10, 2), 1)
        w = np.where(q > p, (pos[None] - p) / np.maximum(q - p, 1), 0.0)[..., None]
        res = np.where(valid[..., None], vp + w * (vq - vp), np.nan).astype(np.float32)
        out[s:s + chunk] = res
    if np.isnan(out).any():
        fill = np.nanmedian(out.reshape(-1, 10), 0)
        out = np.where(np.isnan(out), fill, out)
    return out


# ---------------- monthly composites (as in release code/rev_baselines.py) ----------------
def monthly(X, ok, months):
    """X (N, T, 10) reflectance, ok (N, T) clear -> (N, 12, 10) monthly median, missing months interpolated
    circularly over the year; (N, 12) bool month had a clear observation."""
    N = X.shape[0]
    v = np.where(ok[..., None], X, np.nan).astype(np.float32)
    out = np.full((N, 12, 10), np.nan, np.float32)
    for m in range(12):
        sel = months == m + 1
        if sel.any():
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out[:, m] = np.nanmedian(v[:, sel], 1)
    have = ~np.isnan(out[..., 0])
    t = np.arange(36)
    for n in np.where(~have.all(1))[0]:
        good = np.tile(have[n], 3)
        if good.any():
            a3 = np.concatenate([out[n]] * 3)
            for b in range(10):
                out[n, :, b] = np.interp(np.arange(12, 24), t[good], a3[good, b])
    if np.isnan(out).any():                                        # pixel without any clear date
        fill = np.nanmedian(out.reshape(-1, 10), 0)
        out = np.where(np.isnan(out), fill, out)
    return out, have
