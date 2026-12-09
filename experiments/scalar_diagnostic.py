"""Scalar risk diagnostic against the observed risk ratio, with real features and simulated labels.

Labels are drawn from a Bradley-Terry model with a known parameter on rank-r projections of real pair features,
with a common parameter or source-specific parameters. Reports the predicted and the observed risk ratio of
passive and active selection.

Usage:
    python scalar_diagnostic.py --cells shp_qwen --seeds 30 --workers 8
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import protocol as P  # noqa: E402

CELLS = {"shp_qwen": dict(dataset="shp", encoder="qwen"),
         "uf_qwen": dict(dataset="uf", encoder="qwen")}
SEED_BASE = 2100

# Grid.  alpha and the band width move the diagnostic across its threshold, so
# the design contains genuine NO cells as well as GO cells.
RANKS = (16, 32)
ALPHAS = (0.2, 0.33, 0.5)
BANDS = (0.15, 0.4, 1.0)        # band half-width as a quantile of |margin|
DELTAS = (0.0, 0.3)             # 0 = common truth; >0 = per-source truths
T_TOTAL = 4000                  # >> r, so the pilot exceeds the rank throughout
SIGNAL = 1.5                    # scale of theta*, sets the Bayes accuracy


def project(Z: np.ndarray, r: int, seed: int) -> np.ndarray:
    """Leading rank-r right singular subspace of a subsample of the design."""
    rng = np.random.RandomState(seed)
    sub = Z[rng.choice(len(Z), min(6000, len(Z)), replace=False)]
    G = sub @ sub.T
    mu, W = np.linalg.eigh(G)
    order = np.argsort(mu)[::-1][:r]
    U = sub.T @ W[:, order]
    U /= np.maximum(np.linalg.norm(U, axis=0, keepdims=True), 1e-300)
    return Z @ U


def run_config(Zr, source, r, alpha, band_q, delta, seed) -> dict:
    rng = np.random.RandomState(seed * 7717 + r * 31 + int(1000 * alpha)
                                + int(100 * band_q) + int(10 * delta))
    n, d = Zr.shape
    ks = [k for k in np.unique(source) if (source == k).sum() > 500 and k != ""]
    if len(ks) < 2:
        return {}

    # --- known truth, common or per-source -----------------------------
    th_star = rng.randn(d); th_star *= SIGNAL / np.linalg.norm(th_star)
    th_k = {}
    for k in ks:
        v = rng.randn(d); v -= v @ th_star / (th_star @ th_star) * th_star
        v *= 1.0 / max(np.linalg.norm(v), 1e-12)
        th_k[k] = th_star + delta * SIGNAL * v
    lin = np.zeros(n)
    for k in ks:
        m = source == k
        lin[m] = Zr[m] @ th_k[k]
    y = (rng.rand(n) < 1.0 / (1.0 + np.exp(-lin))).astype(float)

    # --- split, pilot, and the two arms --------------------------------
    perm = rng.permutation(n)
    n_test = n // 4
    test, pool = perm[:n_test], perm[n_test:]
    T1 = max(int(alpha * T_TOTAL), r + 20)          # pilot EXCEEDS the rank
    pilot = pool[:T1]
    cand = pool[T1:]
    # Proposition 1 is asymptotic MLE theory.  A material ridge biases both arms
    # identically and, because that bias is common, drives the risk RATIO toward
    # 1 regardless of the design -- which would make the test vacuous.  With
    # r <= 32 and n = 4000 the unpenalised MLE is well conditioned, so the
    # penalty is set to a numerical stabiliser only (lambda_eff = 1e-6).
    C = 1.0 / (1e-6 * T_TOTAL)
    th_pilot = P.fit(Zr[pilot], y[pilot], C)

    absm = np.abs(Zr[cand] @ th_pilot)
    thr = np.quantile(absm, band_q)
    band = cand[absm <= thr]
    n_take = min(T_TOTAL - T1, len(band))
    if n_take < 50:
        return {}
    act = np.concatenate([pilot, band[rng.choice(len(band), n_take, replace=False)]])
    pas = pool[:T_TOTAL]

    th_act = P.fit(Zr[act], y[act], C)
    th_pas = P.fit(Zr[pas], y[pas], C)

    # --- the estimand, against the KNOWN truth --------------------------
    Zt = Zr[test]
    lin_t = np.zeros(len(test))
    for k in ks:
        m = source[test] == k
        lin_t[m] = Zt[m] @ th_k[k]
    p = 1.0 / (1.0 + np.exp(-lin_t))
    w = p * (1.0 - p)
    H = (Zt * w[:, None]).T @ Zt / len(test)

    def quad(th):
        dv = th - th_star
        return float(0.5 * dv @ H @ dv)

    def xs_ll(th):
        from scipy.special import expit
        pm = expit(Zt @ th)
        pm = np.clip(pm, 1e-9, 1 - 1e-9)
        ll = -np.mean(p * np.log(pm) + (1 - p) * np.log(1 - pm))
        ent = -np.mean(p * np.log(np.clip(p, 1e-9, 1)) +
                       (1 - p) * np.log(np.clip(1 - p, 1e-9, 1)))
        return float(ll - ent)                      # excess log loss, exact

    # --- the prediction, from the pilot only ----------------------------
    band_local = np.argsort(np.abs(Zr[pilot] @ th_pilot))[
        :max(10, int(band_q * len(pilot)))]
    # chi_nu estimated from the band, not assumed to be 1: the grid varies band
    # width, and a full-width band has the pool's average Fisher weight rather
    # than the peak's.  Assuming 1 makes R_F largest exactly where the band buys
    # nothing.
    pr = P.primitives(Zr[pilot], th_pilot, band_local, alpha=alpha, rank=r,
                      chi_nu=None, tau=1.0)
    return {
        "r": r, "alpha": alpha, "band_q": band_q, "delta": delta, "seed": seed,
        "predicted_R_F_r": pr["R_F_r"], "predicted_R_F_deff": pr["R_F_deff"],
        "decision_r": pr["decision_r"], "pilot_stable": pr["pilot_stable"],
        "eta_perp": pr["eta_perp"], "rho_perp_min": pr["rho_perp_min"],
        "d_eff": pr["d_eff"],
        "observed_ratio_quad": float(quad(th_pas) / max(quad(th_act), 1e-12)),
        "observed_ratio_xsll": float(xs_ll(th_pas) / max(xs_ll(th_act), 1e-12)),
        "quad_pass": quad(th_pas), "quad_act": quad(th_act),
        "acc_pas": float(np.mean((Zt @ th_pas > 0) == (y[test] > 0.5))),
        "acc_act": float(np.mean((Zt @ th_act > 0) == (y[test] > 0.5))),
    }


def summarise(rows):
    import numpy as np
    from scipy.stats import spearmanr
    ok = [r for r in rows if r and np.isfinite(r["predicted_R_F_r"])]
    if not ok:
        return {}
    pred = np.array([r["predicted_R_F_r"] for r in ok])
    obs_q = np.array([r["observed_ratio_quad"] for r in ok])
    obs_l = np.array([r["observed_ratio_xsll"] for r in ok])
    go = np.array([r["decision_r"] == "GO" for r in ok])
    out = {"n": len(ok), "n_GO": int(go.sum()), "n_NO": int((~go).sum())}
    for tag, obs in (("quad", obs_q), ("excess_log_loss", obs_l)):
        rho, pv = spearmanr(pred, obs)
        out[tag] = {
            "spearman_pred_vs_obs": float(rho), "p": float(pv),
            "median_pred": float(np.median(pred)),
            "median_obs": float(np.median(obs)),
            "sign_agreement": float(np.mean((pred > 1) == (obs > 1))),
            "obs_ratio_when_GO": float(np.median(obs[go])) if go.any() else None,
            "obs_ratio_when_NO": float(np.median(obs[~go])) if (~go).any() else None,
            "always_go_baseline": float(np.mean(obs > 1)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["shp_qwen"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for name in args.cells:
        spec = CELLS[name]
        t0 = time.time()
        print(f"\n=== S1 {name}: {spec} ===", flush=True)
        Zo, _, prompt_ids, source = P.load_cell(spec["dataset"], spec["encoder"])
        print(f"    loaded {Zo.shape}  [{time.time()-t0:.0f}s]", flush=True)

        proj = {r: project(Zo, r, SEED_BASE) for r in RANKS}
        del Zo
        print(f"    projected to ranks {list(RANKS)}  [{time.time()-t0:.0f}s]",
              flush=True)

        grid = list(itertools.product(RANKS, ALPHAS, BANDS, DELTAS,
                                      P.seed_schedule(args.seeds, SEED_BASE)))
        import multiprocessing as mp
        rows = []
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = [pool.apply_async(run_config,
                                    (proj[r], source, r, a, b, dl, sd))
                   for r, a, b, dl, sd in grid]
            for i, rr in enumerate(res):
                rows.append(rr.get())
                if (i + 1) % 100 == 0:
                    print(f"    {i+1}/{len(grid)}", flush=True)

        summ = summarise(rows)
        if summ:
            print(f"    {summ['n']} configurations, {summ['n_GO']} GO / "
                  f"{summ['n_NO']} NO", flush=True)
            for tag in ("quad", "excess_log_loss"):
                v = summ[tag]
                print(f"    {tag:<16} Spearman(pred, obs) {v['spearman_pred_vs_obs']:+.3f} "
                      f"(p={v['p']:.2g}); sign agreement {100*v['sign_agreement']:.0f}%; "
                      f"median obs GO {v['obs_ratio_when_GO']} vs NO "
                      f"{v['obs_ratio_when_NO']}; always-go baseline "
                      f"{100*v['always_go_baseline']:.0f}%", flush=True)

        path = P.write_record("S1", {"tag": name, **spec},
                              {"ranks": list(RANKS), "alphas": list(ALPHAS),
                               "bands": list(BANDS), "deltas": list(DELTAS),
                               "T_total": T_TOTAL, "signal": SIGNAL,
                               "seeds": args.seeds},
                              [r for r in rows if r], summ,
                              "scalar_diagnostic.py", t0)
        print(f"    wrote {path.name}  [{time.time()-t0:.0f}s]", flush=True)
        del proj
    return 0


if __name__ == "__main__":
    sys.exit(main())
