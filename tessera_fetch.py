"""Fetch TESSERA v1.1 embeddings (Feng et al. 2025; dClimate icechunk store on AWS Open Data, UTM 48N, 10 m) for the
10 labelled sites, years 2023-2025. Runs in a Python 3.12 env with icechunk + zarr>=3.3.

    python tessera_fetch.py   ->  data/tessera/site_<pid>_<year>.npz  (emb float16 (H, W, 128), s2_obs (H, W))

Pixel alignment: the ViCoffee-S2 grid (EPSG:32648, x0 / y1 = upper-left corner, 10 m) and the TESSERA grid share
the CRS; each site pixel centre is matched to the TESSERA pixel whose centre coordinate is nearest, and the
largest offset is reported.
"""
import os
from pathlib import Path

import h5py
import icechunk
import numpy as np
import zarr

S2 = Path(os.environ.get("VICOFFEE_DATA", "data")) / "s2_10m_2023_2025.h5"
OUTD = Path(os.environ.get("TESSERA_DIR", "data/tessera"))
OUTD.mkdir(parents=True, exist_ok=True)
YEARS = [2023, 2024, 2025]

st = icechunk.s3_storage(bucket="tessera-embeddings", prefix="v1.1/dclimate.icechunk", region="us-west-2",
                         anonymous=True)
g = zarr.open_group(icechunk.Repository.open(st).readonly_session("main").store, mode="r")["48N"]
E, N = g["easting"][:], g["northing"][:]
T = [int(np.datetime64(int(t), "ns").astype("datetime64[Y]").astype(int) + 1970) for t in g["time"][:]]
print("tessera years", T, "easting step", E[1] - E[0], "northing step", N[1] - N[0])

with h5py.File(S2, "r") as f:
    for pid in f["labeled"]:
        a = f["labeled"][pid].attrs
        H, W = f[f"labeled/{pid}/SCL"].shape[1:]
        xc = a["x0"] + 10 * (np.arange(W) + 0.5)
        yc = a["y1"] - 10 * (np.arange(H) + 0.5)
        ci = np.abs(E[:, None] - xc[None]).argmin(0)
        ri = np.abs(N[:, None] - yc[None]).argmin(0)
        off = max(np.abs(E[ci] - xc).max(), np.abs(N[ri] - yc).max())
        r0, r1, c0, c1 = ri.min(), ri.max() + 1, ci.min(), ci.max() + 1
        for y in YEARS:
            k = T.index(y)
            emb = g["embeddings"][k, r0:r1, c0:c1, :]
            sc = g["scales"][k, r0:r1, c0:c1]
            obs = g["s2_obs_count"][k, r0:r1, c0:c1]
            emb = (emb.astype(np.float32) * sc[..., None])[np.ix_(ri - r0, ci - c0)]
            obs = obs[np.ix_(ri - r0, ci - c0)]
            np.savez_compressed(OUTD / f"site_{pid}_{y}.npz", emb=emb.astype(np.float16), s2_obs=obs)
            print(pid, y, emb.shape, f"max offset {off:.1f} m", f"nan {np.isnan(emb).mean():.4f}", flush=True)
