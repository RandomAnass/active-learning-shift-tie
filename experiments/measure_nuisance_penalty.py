"""Relative nuisance penalty of the zero band and the nu = 6 peak band on a ternary feature cache (App. B)."""
import os, sys, json, glob
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ.setdefault(v,"4")
import numpy as np
sys.path.insert(0, ".")
import run_arena55k_ties as A
import run_uf_ties as U

def rk_funcs(xi, nu):
    u = 2*np.cosh(xi); E = nu*u + nu**2 + 1
    lam = nu**2*(nu*u+2)/E**2
    gam = -2*nu**3*np.sinh(xi)/E**2
    tau = nu**2*((nu**3+3*nu)*u + 6*nu**2 + 2)/((nu**2-1)*E**2)
    return lam, gam, tau

def penalty(zb, xib, theta, nu):
    lam, gam, tau = rk_funcs(xib, nu)
    th = theta/np.linalg.norm(theta)
    par = zb @ th                       # parallel coordinate
    zperp = zb - np.outer(par, th)
    v = (gam[:,None]*zb).sum(0); vpar = v @ th; vperp = v - vpar*th
    tau_tot = tau.sum()
    main_perp = float((lam * (zperp**2).sum(1)).sum())        # tr sum lam z_perp z_perp^T
    main_par = float((lam * par**2).sum())
    return dict(n=int(len(zb)), tau_tot=float(tau_tot),
                perp_penalty=float(vperp@vperp/tau_tot), perp_main=main_perp, perp_rel=float(vperp@vperp/tau_tot/main_perp),
                par_penalty=float(vpar**2/tau_tot), par_main=main_par, par_rel=float(vpar**2/tau_tot/main_par))

def main(axis="truthfulness", n_batch=2000, seed=0, hist_max_prompts=8000):
    import time; t0=time.time()
    rec = sorted(glob.glob(f"results/UF_TIES_{axis.upper()}_*.json"))[-1]
    d = json.load(open(rec)); C = float(d["history"]["C_selected"]["ll"])
    zm = np.load(d["feats"], mmap_mode="r"); meta = np.load(d["meta"], allow_pickle=True)
    aspects = list(meta["aspects"]); ax = aspects.index(axis)
    lab = meta["labels"][:, ax].astype(int); pid = meta["prompt_ids"].astype(int)
    norms = np.empty(len(zm), np.float32)
    for a in range(0, len(zm), 50_000):
        blk = np.asarray(zm[a:a + 50_000]); norms[a:a + 50_000] = np.linalg.norm(blk, axis=1)
    finite = np.isfinite(norms); med = float(np.median(norms[finite & (norms > 0)]))
    keep = (lab != 9) & finite & ~(finite & (norms <= 0.01 * med))
    idx_keep = np.where(keep)[0]
    z = np.ascontiguousarray(zm[idx_keep]); del zm
    y = lab[idx_keep].copy(); ph = pid[idx_keep].astype(str)
    flip = np.random.RandomState(U.SPLIT_SEED + 7).rand(len(z)) < 0.5
    z[flip] *= -1; y[flip] *= -1
    groups = np.unique(ph); gperm = np.random.RandomState(U.SPLIT_SEED).permutation(len(groups))
    n_h, n_p = int(0.3 * len(groups)), int(0.5 * len(groups))
    gset = {g: ("hist" if i < n_h else "pool" if i < n_h + n_p else "test") for i, g in enumerate(groups[gperm])}
    part = np.array([gset[g] for g in ph])
    hist, pool, test = (np.where(part == s_)[0] for s_ in ("hist", "pool", "test"))
    if hist_max_prompts:
        hp = np.unique(ph[hist]); hp = hp[np.random.RandomState(U.SPLIT_SEED + 1).permutation(len(hp))[:hist_max_prompts]]
        hist = hist[np.isin(ph[hist], hp)]
    print(f"{axis}: kept {len(z)} hist {len(hist)} pool {len(pool)} [{time.time()-t0:.0f}s]", flush=True)
    th_h, nu_h, s_h, cap_h = A.fit_calibrated(z[hist], y[hist], ph[hist], C, 0, "rk")   # returns the calibrated s*theta
    theta = np.asarray(th_h, dtype=np.float64)
    print(f"history fit: nu={nu_h:.3f} (record {d['nu_hist']:.3f}) s={s_h:.3f} C={C:g} [{time.time()-t0:.0f}s]", flush=True)
    xi_pool = U.margins(z, pool, theta)
    rng = np.random.RandomState(seed)
    out = dict(record=os.path.basename(rec), axis=axis, nu=float(nu_h), C=C, n_batch=n_batch, n_pool=int(len(pool)), bands={})
    xi6 = A.xi_star(6.0)
    for name, center in (("zero", 0.0), ("peak6", xi6), ("peak_nu_hat", A.xi_star(nu_h) if nu_h > 3 else 0.0)):
        order = np.argsort(np.abs(np.abs(xi_pool) - center))[:n_batch]
        out["bands"][name] = dict(center=float(center), **penalty(np.asarray(z[pool[order]], dtype=np.float64), xi_pool[order], theta, nu_h))
    order = rng.choice(len(pool), n_batch, replace=False)
    out["bands"]["uniform"] = dict(center=None, **penalty(np.asarray(z[pool[order]], dtype=np.float64), xi_pool[order], theta, nu_h))
    # also the moment condition itself: ||E_band[gamma z_perp]|| relative to E_band[|gamma| ||z_perp||]
    path = f"results/NUISANCE_PENALTY_{axis}_{n_batch}.json"; json.dump(out, open(path, "w"), indent=1)
    for k, b in out["bands"].items():
        print(f"  {k:12s} n={b['n']} perp_rel={b['perp_rel']:.2e} (penalty {b['perp_penalty']:.3g} vs main {b['perp_main']:.3g})  par_rel={b['par_rel']:.3f}", flush=True)
    print("wrote", path, f"[{time.time()-t0:.0f}s]")

if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["truthfulness"]), n_batch=int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
