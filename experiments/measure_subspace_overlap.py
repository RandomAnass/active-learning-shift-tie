"""Overlap of the per-source Fisher subspaces on SHP/Qwen features.

For the eight largest sources, overlap(j, k) = ||U_j^T U_k||_F^2 / 64 with U_k the top-64 eigenvectors of the
per-source Fisher matrix; r/d is the value for random subspaces.

Usage:
    python measure_subspace_overlap.py
"""
import json
import os
import time

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import sys
sys.path.insert(0, ".")
import protocol as P
from scipy.special import expit

RANK = 64
N_SOURCES = 8
SEED = 3100  # the allocation experiment's SEED_BASE: same orientation and splits

t0 = time.time()
Z0, _, pid, src = P.load_cell("shp", "qwen")
Z, y = P.orient(Z0, seed=SEED)
splits = P.make_splits(pid, src, seed=SEED)
ref = splits.ref
d = Z.shape[1]

counts = {k: int((src[ref] == k).sum()) for k in np.unique(src) if k != ""}
ks = sorted(counts, key=counts.get, reverse=True)[:N_SOURCES]
print(f"d={d}; sources: {[(k, counts[k]) for k in ks]}", flush=True)

U = {}
for k in ks:
    ridx = ref[src[ref] == k]
    th = P.fit(Z[ridx], y[ridx], 1.0)
    w = expit(Z[ridx] @ th)
    w = w * (1 - w)
    Zk = Z[ridx] * np.sqrt(w)[:, None]
    # top-RANK eigenvectors of I_k = Zk^T Zk / n via the Gram trick
    G = Zk @ Zk.T
    mu, W = np.linalg.eigh(G)
    o = np.argsort(mu)[::-1][:RANK]
    Uk = Zk.T @ W[:, o]
    Uk /= np.maximum(np.linalg.norm(Uk, axis=0, keepdims=True), 1e-30)
    Q, _ = np.linalg.qr(Uk)
    U[k] = Q
    print(f"  {k}: n={len(ridx)} basis done [{time.time()-t0:.0f}s]", flush=True)

pairs = {}
for i, a in enumerate(ks):
    for b in ks[i + 1:]:
        pairs[f"{a}|{b}"] = float(np.sum((U[a].T @ U[b]) ** 2) / RANK)
vals = np.array(list(pairs.values()))
out = dict(cell="shp_qwen", rank=RANK, d=int(d), n_sources=N_SOURCES,
           seed=SEED, ridge_C=1.0,
           definition="mean squared canonical correlations of top-64 "
                      "eigenspaces of per-source Fisher matrices at "
                      "per-source reference fits",
           sources={k: counts[k] for k in ks}, pairs=pairs,
           min=float(vals.min()), max=float(vals.max()),
           mean=float(vals.mean()), random_baseline=float(RANK / d))
with open("results/SUBSPACE_shp_qwen.json", "w") as f:
    json.dump(out, f, indent=1)
print(f"\noverlap over {len(pairs)} pairs: {vals.min():.3f}..{vals.max():.3f} "
      f"(mean {vals.mean():.3f}); random baseline {RANK/d:.3f}")
print(f"wrote results/SUBSPACE_shp_qwen.json  [{time.time()-t0:.0f}s]")
