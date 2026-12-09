"""Relative nuisance penalty of the zero band, the peak band and uniform batches on the chess pool."""
import sys, json, time
import numpy as np
sys.path.insert(0, ".")
import chess_analysis_subset as CX
from run_chess_disjoint import load_with_dates
from measure_nuisance_penalty import penalty

def main(cutoff="2008-01-01", n_players=200, k_min=30, n_batch=2000, seed=0):
    t0 = time.time()
    df = load_with_dates()
    hist = df[df["date"] < cutoff]; pres = df[df["date"] >= cutoff]
    hsub, hplayers, ha, hb, hy = CX.filter_topN_kmin(hist, n_players, k_min)
    th_h, nu_hist, st_h = CX.fit_rk_mle(ha, hb, hy, len(hplayers), return_status=True)
    psub, players, a_idx, b_idx, y = CX.filter_topN_kmin(pres, n_players, k_min)
    th_p, nu_p, st_p = CX.fit_rk_mle(a_idx, b_idx, y, len(players), return_status=True)
    print(f"history: {len(hsub)} games, nu_hist={nu_hist:.4f}; present: {len(psub)} games / {len(players)} players, "
          f"nu_present={nu_p:.4f} [{time.time()-t0:.0f}s]", flush=True)
    n = len(players)
    Z = np.zeros((len(a_idx), n)); Z[np.arange(len(a_idx)), a_idx] = 1.0; Z[np.arange(len(b_idx)), b_idx] -= 1.0
    theta = np.asarray(th_p, dtype=np.float64)
    xi = Z @ theta
    out = dict(cutoff=cutoff, n_history=int(len(hsub)), nu_hist=float(nu_hist), n_present=int(len(psub)),
               n_players=int(n), nu_present=float(nu_p), n_batch=n_batch, bands={})
    rng = np.random.RandomState(seed)
    for name, center in (("zero", 0.0), ("peak_hist", CX.xi_peak(nu_hist) if nu_hist > 3 else 0.0), ("peak6", CX.xi_peak(6.0))):
        order = np.argsort(np.abs(np.abs(xi) - center))[:n_batch]
        out["bands"][name] = dict(center=float(center), **penalty(Z[order], xi[order], theta, nu_hist))
    order = rng.choice(len(xi), n_batch, replace=False)
    out["bands"]["uniform"] = dict(center=None, **penalty(Z[order], xi[order], theta, nu_hist))
    path = f"results/NUISANCE_PENALTY_chess_{cutoff[:4]}_{n_batch}.json"; json.dump(out, open(path, "w"), indent=1)
    for k, b in out["bands"].items():
        print(f"  {k:10s} n={b['n']} center={b['center']} perp_rel={b['perp_rel']:.3e} par_rel={b['par_rel']:.3f}", flush=True)
    print("wrote", path, f"[{time.time()-t0:.0f}s]")

if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["2008-01-01"]))
