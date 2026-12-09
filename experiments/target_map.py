"""Predicted against observed accuracy differences of the allocation arms.

For each arm, theta(m) = (sum_k m_k I_k)^-1 sum_k m_k I_k theta_k is computed from per-source reference fits and
the arm's source mixture, and its predicted q-weighted accuracy is compared with the recorded one.

Usage:
    python target_map.py --cells shp_qwen uf_qwen shp_mistral uf_mistral
"""
import json, glob, os, sys
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
sys.path.insert(0, ".")
import protocol as P
from scipy.stats import spearmanr, pearsonr

import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--cells", nargs="+", default=None)
_ap.add_argument("--min-ref", type=int, default=800)
_ARGS,_ = _ap.parse_known_args()
CELLS_ALL = {"shp_qwen": ("shp","qwen"), "uf_qwen": ("uf","qwen"),
             "shp_mistral": ("shp","mistral"), "uf_mistral": ("uf","mistral"),
             "hs_qwen": ("helpsteer3","qwen"), "hs_mistral": ("helpsteer3","mistral")}
CELLS = {k: v for k, v in CELLS_ALL.items()
         if _ARGS.cells is None or k in _ARGS.cells}
OUT_SUFFIX = "_" + "_".join(CELLS) if _ARGS.cells else ""
RANK = 64
rows_out = []

for tag,(ds,enc) in CELLS.items():
    recs = sorted(glob.glob(f"results/allocation_design_{tag}_*.json"))
    if not recs: continue
    rec = json.load(open(recs[-1]))
    Z0,_,pid,src = P.load_cell(ds,enc)
    Z,y = P.orient(Z0, seed=3100)          # the allocation experiment's SEED_BASE
    splits = P.make_splits(pid, src, seed=3100)
    ref = splits.ref
    # per-source reference fits and Fisher blocks on a shared rank basis
    rng = np.random.RandomState(0)
    Ub_idx = ref[rng.choice(len(ref), min(6000,len(ref)), replace=False)]
    G = Z[Ub_idx] @ Z[Ub_idx].T
    mu,W = np.linalg.eigh(G); o = np.argsort(mu)[::-1][:RANK]
    U = Z[Ub_idx].T @ W[:,o]; U /= np.maximum(np.linalg.norm(U,axis=0,keepdims=True),1e-30)
    Q,_ = np.linalg.qr(U)
    Zr = Z @ Q
    ks = [k for k in np.unique(src) if (src[ref]==k).sum() >= _ARGS.min_ref and k != ""]
    th_k, I_k = {}, {}
    from scipy.special import expit
    for k in ks:
        ridx = ref[src[ref]==k]
        th = P.fit(Zr[ridx], y[ridx], 1.0)
        th_k[k] = th
        w = expit(Zr[ridx] @ th); w = w*(1-w)
        I_k[k] = (Zr[ridx]*w[:,None]).T @ Zr[ridx]/len(ridx) + 1e-4*np.eye(RANK)
    test = splits.test
    # per-seed arm mixtures are not stored; use the arm DEFINITIONS' mixtures:
    # q_prop -> q, pool_prop -> pi, design -> mean m_star, margin -> unknown.
    # We therefore evaluate the three arms with known mixtures.
    by_cfg = {}
    for r in rec["per_seed"]:
        if r is None: continue
        key = (r["target"], r["lam"])
        by_cfg.setdefault(key, []).append(r)
    for (target, lam), rs in sorted(by_cfg.items()):
        if target not in ks: continue
        pi = {k: float((src[splits.acq_fit]==k).sum()) for k in ks}
        tot = sum(pi.values()); pi = {k:v/tot for k,v in pi.items()}
        q = {k:(1-lam)*pi[k] + lam*(1.0 if k==target else 0.0) for k in ks}
        mstar = {}
        for r in rs:
            for k,v in r["m_star"].items():
                if k in ks: mstar[k] = mstar.get(k,0.0)+v
        tot = sum(mstar.values()); mstar = {k:v/tot for k,v in mstar.items()}
        def theta_of(m):
            A = sum(m.get(k,0)*I_k[k] for k in ks)
            b = sum(m.get(k,0)*I_k[k]@th_k[k] for k in ks)
            return np.linalg.solve(A,b)
        def qacc(th):
            num=den=0.0
            for k in ks:
                ti = test[src[test]==k]
                if len(ti)<150 or q.get(k,0)<=0: continue
                a = float(np.mean(((Zr[ti]@th)>0)==(y[ti]>0.5)))
                num += q[k]*a; den += q[k]
            return num/max(den,1e-12)
        pred = {arm: qacc(theta_of(m)) for arm,m in
                [("q_prop",q),("pool_prop",pi),("design",mstar)]}
        obs = {arm: float(np.mean([r["arms"][arm]["q_acc"] for r in rs]))
               for arm in ("q_prop","pool_prop","design")}
        for arm in ("pool_prop","design"):
            rows_out.append(dict(cell=tag,target=target,lam=lam,arm=arm,
                pred_delta=100*(pred[arm]-pred["q_prop"]),
                obs_delta=100*(obs[arm]-obs["q_prop"])))
        print(f"{tag} {target}@{lam}: pred(design-qp) {100*(pred['design']-pred['q_prop']):+.2f} "
              f"obs {100*(obs['design']-obs['q_prop']):+.2f} | pred(pool-qp) "
              f"{100*(pred['pool_prop']-pred['q_prop']):+.2f} obs "
              f"{100*(obs['pool_prop']-obs['q_prop']):+.2f}", flush=True)

pd = np.array([r["pred_delta"] for r in rows_out])
od = np.array([r["obs_delta"] for r in rows_out])
rho_s, p_s = spearmanr(pd, od); rho_p, p_p = pearsonr(pd, od)
print(f"\nPREDICTION TEST over {len(rows_out)} (cell,target,lam,arm) points:")
print(f"  Spearman {rho_s:+.3f} (p={p_s:.2g})   Pearson {rho_p:+.3f} (p={p_p:.2g})")
print(f"  sign agreement {100*np.mean((pd>0)==(od>0)):.0f}%")
out = f"results/target_map{OUT_SUFFIX}.json" if _ARGS.min_ref == 800 else f"results/target_map{OUT_SUFFIX}_minref{_ARGS.min_ref}.json"
json.dump(dict(points=rows_out, spearman=rho_s, pearson=rho_p,
               sign_agreement=float(np.mean((pd>0)==(od>0)))),
          open(out,"w"), indent=1)
print("wrote", out)
