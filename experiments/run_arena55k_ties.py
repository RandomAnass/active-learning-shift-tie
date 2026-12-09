"""Pair selection on Arena-55k with ties: uniform, zero-margin band and off-center band.

Ridge penalty selected on a pilot validation fold and shared by all arms; temperature and nu fitted on
cross-fitted margins. --model chooses the Rao-Kupper (rk) or Davidson tie likelihood.

Usage:
    python run_arena55k_ties.py [--model rk] [--Ts 2000 10000] [--seeds 10]
"""
import argparse
import hashlib
import json
import os
from datetime import datetime

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "4"

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize
from scipy.special import logsumexp

NU_OFF = 6.0
SPLIT_SEED = 0
C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)   # protocol.C_GRID
VAL_FRAC = 0.25
K_FOLDS = 5
MAX_ITER = 2000


def xi_star(nu):
    t = 0.5 * ((nu - 3 / nu) + np.sqrt((nu - 3 / nu) ** 2 - 4))
    return float(np.log(t))


def davidson_logp(xi, nu):
    """log P(+), log P(0), log P(-) under the Davidson-type form used by
    the original protocol script (its function was named rk_logp), no clipping."""
    l0 = np.full_like(xi, np.log(nu - 1.0))
    lse = logsumexp(np.stack([xi, -xi, l0], 1), axis=1)
    return xi - lse, l0 - lse, -xi - lse


def rk_true_logp(xi, nu):
    """log P(+), log P(0), log P(-) under the paper's eq. (1) (asymmetric
    Rao-Kupper); identical algebra to rk_logp in fit_tie_parameters.py, no clip."""
    ln = np.log(nu)
    lp = xi - np.logaddexp(ln, xi)            # log p+
    lm = -np.logaddexp(0.0, xi + ln)          # log p-
    l0 = (np.log(nu * nu - 1.0) + xi - np.logaddexp(ln, xi)
          - np.logaddexp(0.0, xi + ln))       # log p0
    return lp, l0, lm


LOGP = {"davidson": davidson_logp, "rk": rk_true_logp}


def rk_logp(xi, nu, model):
    return LOGP[model](xi, nu)


def rk_nll(xi, y, nu, model):
    lp, l0, lm = rk_logp(xi, nu, model)
    return -float(np.where(y == 1, lp, np.where(y == -1, lm, l0)).sum())


def fit_scale_nu(xi_raw, y, model):
    """Joint (temperature s, nu) ternary MLE on given (held-out) margins."""
    def nll(p):
        return rk_nll(np.exp(p[0]) * xi_raw, y, 1.0 + np.exp(p[1]), model)
    best = None
    for x0 in ([0.0, 0.0], [-2.0, 0.0], [2.0, 0.0]):
        r = minimize(nll, x0=x0, method="Nelder-Mead",
                     options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 800})
        if best is None or r.fun < best.fun:
            best = r
    return float(np.exp(best.x[0])), float(1.0 + np.exp(best.x[1]))


def fit_dir(z, y, C):
    from sklearn.linear_model import LogisticRegression
    dec = y != 0
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=MAX_ITER,
                            solver="lbfgs")
    lr.fit(z[dec], (y[dec] == 1).astype(int))
    return lr.coef_[0], int(np.max(lr.n_iter_)) >= MAX_ITER


def group_folds(groups, k, seed):
    """Fold id per row, prompt-disjoint (rows sharing a prompt share a fold)."""
    ug = np.unique(groups)
    perm = np.random.RandomState(seed).permutation(len(ug))
    fold_of = {g: i % k for i, g in enumerate(ug[perm])}
    return np.array([fold_of[g] for g in groups])


def oof_margins(z, y, groups, C, seed):
    folds = group_folds(groups, K_FOLDS, seed)
    xi = np.zeros(len(y))
    capped = 0
    for f in range(K_FOLDS):
        tr, te = folds != f, folds == f
        th, cap = fit_dir(z[tr], y[tr], C)
        capped += cap
        xi[te] = z[te] @ th
    return xi, capped


def fit_calibrated(z, y, groups, C, seed, model, cal_mask=None):
    """theta (full fit at C) scaled by s from OOF margins; nu from OOF.

    cal_mask: rows whose OOF margins are used for the (s, nu) fit (default all).
    """
    xi_oof, capped = oof_margins(z, y, groups, C, seed)
    th, cap = fit_dir(z, y, C)
    m = np.ones(len(y), bool) if cal_mask is None else cal_mask
    s, nu = fit_scale_nu(xi_oof[m], y[m], model)
    return s * th, nu, s, capped + cap


def evaluate(theta, nu, z, y, model):
    xi = z @ theta
    lp, l0, lm = rk_logp(xi, nu, model)
    P = np.stack([lp, l0, lm], 1)
    pred = np.array([1, 0, -1])[P.argmax(1)]
    dec = y != 0
    return {"outcome_acc": float((pred == y).mean()),
            "decisive_pacc": float((np.sign(xi[dec]) == y[dec]).mean()),
            "ternary_logloss": rk_nll(xi, y, nu, model) / len(y),
            "tie_pred_frac": float((pred == 0).mean())}


def const_logloss(y_fit, y_eval):
    f = np.array([(y_fit == k).mean() for k in (1, 0, -1)])
    fe = np.array([(y_eval == k).mean() for k in (1, 0, -1)])
    return float(-(fe * np.log(np.clip(f, 1e-12, 1))).sum())


def select_C(z, y, groups, seed, model):
    """Validation fold inside the pilot: 25% of pilot prompt groups."""
    ug = np.unique(groups)
    perm = np.random.RandomState(seed + 10_000).permutation(len(ug))
    val_g = set(ug[perm[:max(1, int(VAL_FRAC * len(ug)))]])
    val = np.array([g in val_g for g in groups])
    fit = ~val
    rec = {}
    for C in C_GRID:
        th, cap = fit_dir(z[fit], y[fit], C)
        xi_v = z[val] @ th
        s, nu = fit_scale_nu(xi_v, y[val], model)
        ev = evaluate(s * th, nu, z[val], y[val], model)
        rec[C] = {"val_ll": ev["ternary_logloss"], "val_pacc": ev["decisive_pacc"],
                  "val_outcome_acc": ev["outcome_acc"], "nu_val": nu,
                  "theta_norm": float(np.linalg.norm(th)), "hit_cap": bool(cap)}
    pick = {"ll": min(C_GRID, key=lambda c: rec[c]["val_ll"]),
            "pacc": max(C_GRID, key=lambda c: (rec[c]["val_pacc"], -c)),
            "outcome_acc": max(C_GRID, key=lambda c: (rec[c]["val_outcome_acc"], -c))}
    return pick, {str(c): v for c, v in rec.items()}, int(val.sum()), int(fit.sum())


def run_cell(T, seed, z, y, ph, pool, test, y_hist, model):
    n_pilot = min(2000, T // 3)
    n_batch = T - n_pilot
    rng = np.random.RandomState(1000 + seed)           # same draws as original
    pilot = rng.choice(pool, n_pilot, replace=False)
    rest = np.setdiff1d(pool, pilot)
    uniform_idx = rng.choice(rest, n_batch, replace=False)
    picks, grid_rec, n_val, n_fit = select_C(z[pilot], y[pilot], ph[pilot], seed,
                                             model)
    row = {"T": T, "seed": seed, "n_pilot": int(n_pilot), "n_val": n_val,
           "n_fit": n_fit, "C_selected": {k: float(v) for k, v in picks.items()},
           "C_grid_val": grid_rec, "runs": {}}
    yt = y[test]
    baselines = {"const_hist": const_logloss(y_hist, yt),
                 "const_oracle": const_logloss(yt, yt),
                 "const_uniform": float(np.log(3))}
    row["baselines"] = baselines
    for sel in ("ll", "pacc"):
        C = picks[sel]
        if sel == "pacc" and C == picks["ll"]:
            row["runs"][sel] = {"same_as": "ll", "C": float(C)}
            continue
        th_p, nu_p, s_p, cap_p = fit_calibrated(z[pilot], y[pilot], ph[pilot],
                                                C, seed, model)
        xi_abs = np.abs(z[rest] @ th_p)
        sel_idx = {"uniform": uniform_idx,
                   "zero_band": rest[np.argsort(xi_abs)[:n_batch]],
                   "off_band": rest[np.argsort(
                       np.abs(xi_abs - xi_star(NU_OFF)))[:n_batch]]}
        run = {"C": float(C), "nu_pilot": nu_p, "s_pilot": s_p,
               "pilot_hit_cap": int(cap_p),
               "band_xi_absmax": {a: float(np.abs(z[i] @ th_p).max())
                                  for a, i in sel_idx.items()
                                  if a == "zero_band"},
               "arms": {}}
        for arm, idx in sel_idx.items():
            tr = np.concatenate([pilot, idx])
            ytr = y[tr]
            xi_oof, capped = oof_margins(z[tr], ytr, ph[tr], C, seed + 20_000)
            th, cap = fit_dir(z[tr], ytr, C)
            pil_mask = np.zeros(len(tr), bool)
            pil_mask[:len(pilot)] = True
            out = {"n_train": int(len(tr)), "hit_cap": int(capped + cap),
                   "train_tie_frac": float((ytr == 0).mean()),
                   "const_train": const_logloss(ytr, yt)}
            for cal, mask in (("cal_train", None), ("cal_pilot", pil_mask)):
                m = np.ones(len(tr), bool) if mask is None else mask
                s, nu = fit_scale_nu(xi_oof[m], ytr[m], model)
                ev = evaluate(s * th, nu, z[test], yt, model)
                ev.update({"nu": nu, "s": s,
                           "beats_const_hist": bool(
                               ev["ternary_logloss"] < baselines["const_hist"])})
                out[cal] = ev
            run["arms"][arm] = out
        row["runs"][sel] = run
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ts", type=int, nargs="+", default=[2000, 10000])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--feats", default="results/arena55k_feats_qwen.npz")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--model", choices=("davidson", "rk"), default="rk")
    ap.add_argument("--cells", nargs="*", default=None,
                    help="optional subset of cells as T:seed (reproduction check)")
    args = ap.parse_args()
    model = args.model
    from datasets import load_dataset
    from joblib import Parallel, delayed

    f = np.load(args.feats, allow_pickle=True)
    z, y = f["z"], f["y"].astype(int)
    ds = load_dataset("lmarena-ai/arena-human-preference-55k")["train"]
    ph = np.array([hashlib.md5(str(r["prompt"]).encode()).hexdigest()
                   for r in ds])
    keep = np.isfinite(z).all(1) & (np.linalg.norm(z, axis=1) > 1e-6)
    z, y, ph = z[keep], y[keep], ph[keep]
    print(f"pairs kept {len(z)} (dropped {int((~keep).sum())}); "
          f"tie fraction {(y == 0).mean():.3f}")

    groups = np.unique(ph)
    gperm = np.random.RandomState(SPLIT_SEED).permutation(len(groups))
    n_h, n_p = int(0.3 * len(groups)), int(0.5 * len(groups))
    gset = {g: ("hist" if i < n_h else "pool" if i < n_h + n_p else "test")
            for i, g in enumerate(groups[gperm])}
    part = np.array([gset[g] for g in ph])
    hist, pool, test = (np.where(part == s)[0] for s in ("hist", "pool", "test"))
    print(f"hist {len(hist)}  pool {len(pool)}  test {len(test)}")

    # external history estimate under the same protocol (C by validation
    # fold inside history, OOF-calibrated s and nu), evaluated on test
    picks_h, grid_h, _, _ = select_C(z[hist], y[hist], ph[hist], 0, model)
    history = {"C_selected": {k: float(v) for k, v in picks_h.items()},
               "C_grid_val": grid_h, "models": {}}
    for sel in ("ll", "pacc"):
        C = picks_h[sel]
        th_h, nu_h, s_h, cap_h = fit_calibrated(z[hist], y[hist], ph[hist], C, 0,
                                                model)
        ev = evaluate(th_h, nu_h, z[test], y[test], model)
        ev.update({"nu": nu_h, "s": s_h, "C": float(C), "hit_cap": int(cap_h)})
        history["models"][sel] = ev
        print(f"history[{sel}] C={C:g} nu_hat={nu_h:.3f} test ll={ev['ternary_logloss']:.4f} "
              f"pacc={ev['decisive_pacc']:.4f} outcome_acc={ev['outcome_acc']:.4f}")
    const_hist = const_logloss(y[hist], y[test])
    print(f"constant predictor (history freqs) test ll = {const_hist:.4f}; "
          f"test entropy = {const_logloss(y[test], y[test]):.4f}")

    cells = [(T, s) for T in args.Ts for s in range(args.seeds)]
    if args.cells:
        want = {tuple(int(v) for v in c.split(":")) for c in args.cells}
        cells = [c for c in cells if c in want]
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_cell)(T, s, z, y, ph, pool, test, y[hist], model)
        for T, s in cells)

    import platform
    import subprocess
    import sys
    import scipy
    import sklearn
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
            text=True).strip()
    except Exception as e:  # pragma: no cover
        git_head = f"unavailable ({e})"
    env = {"python": sys.executable, "python_version": platform.python_version(),
           "numpy": np.__version__, "scipy": scipy.__version__,
           "sklearn": sklearn.__version__, "git_head": git_head,
           "blas_threads": {k: os.environ.get(k) for k in
                            ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                             "OMP_NUM_THREADS")},
           "jobs": args.jobs, "device": "cpu"}
    out = {"script": os.path.basename(__file__), "model": model, "env": env,
           "likelihood": {
               "davidson": "p+=e^xi/d, p-=e^-xi/d, p0=(nu-1)/d, d=e^xi+e^-xi+nu-1",
               "rk": "p+=e^xi/(nu+e^xi), p-=1/(1+nu e^xi), "
                     "p0=(nu^2-1)e^xi/((nu+e^xi)(1+nu e^xi))"}[model],
           "protocol": {"C_grid": list(C_GRID), "val_frac_pilot": VAL_FRAC,
                        "k_folds_oof": K_FOLDS, "clipping": "none (log-domain)",
                        "selectors": ["ll", "pacc"],
                        "calibrations": ["cal_train", "cal_pilot"]},
           "n": {"kept": int(len(z)), "hist": int(len(hist)),
                 "pool": int(len(pool)), "test": int(len(test))},
           "nu_off": NU_OFF, "xi_off": xi_star(NU_OFF),
           "baselines": {"const_hist": const_hist,
                         "const_oracle": const_logloss(y[test], y[test]),
                         "const_uniform": float(np.log(3))},
           "history": history, "results": results, "summary": {}}

    arms = ("uniform", "zero_band", "off_band")
    for sel in ("ll", "pacc"):
        for cal in ("cal_train", "cal_pilot"):
            key = f"{sel}/{cal}"
            S = {}
            for T in sorted({r["T"] for r in results}):
                rows = [r for r in results if r["T"] == T]

                def get(r, arm, m):
                    run = r["runs"][sel]
                    if "same_as" in run:
                        run = r["runs"][run["same_as"]]
                    return run["arms"][arm][cal][m]

                def get_run(r, k):
                    run = r["runs"][sel]
                    if "same_as" in run:
                        run = r["runs"][run["same_as"]]
                    return run[k]
                tab = {}
                for arm in arms:
                    ll = np.array([get(r, arm, "ternary_logloss") for r in rows])
                    d = const_hist - ll
                    tp = st.ttest_1samp(d, 0)
                    tab[arm] = {
                        "ternary_logloss_mean": float(ll.mean()),
                        "ternary_logloss_sd": float(ll.std(ddof=1)),
                        "const_hist": const_hist,
                        "margin_vs_const_hist_mean": float(d.mean()),
                        "margin_vs_const_hist_p": float(tp.pvalue),
                        "seeds_beating_const_hist": int((d > 0).sum()),
                        "outcome_acc_mean": float(np.mean(
                            [get(r, arm, "outcome_acc") for r in rows])),
                        "decisive_pacc_mean": float(np.mean(
                            [get(r, arm, "decisive_pacc") for r in rows])),
                        "nu_mean": float(np.mean([get(r, arm, "nu") for r in rows])),
                        "nu_min": float(np.min([get(r, arm, "nu") for r in rows])),
                        "nu_max": float(np.max([get(r, arm, "nu") for r in rows])),
                        "tie_pred_frac_mean": float(np.mean(
                            [get(r, arm, "tie_pred_frac") for r in rows]))}
                con = {}
                for a, b, tag in (("zero_band", "off_band", "primary"),
                                  ("zero_band", "uniform", "secondary")):
                    g = np.array([100 * (get(r, a, "outcome_acc")
                                         - get(r, b, "outcome_acc")) for r in rows])
                    gl = np.array([get(r, b, "ternary_logloss")
                                   - get(r, a, "ternary_logloss") for r in rows])
                    gp = np.array([100 * (get(r, a, "decisive_pacc")
                                          - get(r, b, "decisive_pacc")) for r in rows])
                    con[f"{a}-vs-{b}"] = {
                        "family": tag,
                        "outcome_acc_pp": float(g.mean()),
                        "outcome_acc_p": float(st.ttest_1samp(g, 0).pvalue),
                        "logloss_gain": float(gl.mean()),
                        "logloss_p": float(st.ttest_1samp(gl, 0).pvalue),
                        "decisive_pacc_pp": float(gp.mean()),
                        "decisive_pacc_p": float(st.ttest_1samp(gp, 0).pvalue)}
                S[str(T)] = {"arms": tab, "contrasts": con,
                             "C_selected": [float(get_run(r, "C")) for r in rows],
                             "nu_pilot": [float(get_run(r, "nu_pilot")) for r in rows]}
            prim = sorted([(T, S[str(T)]["contrasts"]["zero_band-vs-off_band"])
                           for T in sorted({r["T"] for r in results})],
                          key=lambda x: x[1]["outcome_acc_p"])
            S["bh_primary"] = [
                dict(T=T, mean_pp=c["outcome_acc_pp"], p=c["outcome_acc_p"],
                     bh_sig=bool(c["outcome_acc_p"] <= 0.05 * (i + 1) / len(prim)))
                for i, (T, c) in enumerate(prim)]
            out["summary"][key] = S

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "RK" if model == "rk" else "DAVIDSONCHECK"
    path = os.path.join(args.out_dir, f"ARENA55K_TIES_PROTOCOL_{tag}_{ts}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    for key, S in out["summary"].items():
        print(f"\n=== {key} === const_hist={const_hist:.4f}")
        for T in sorted({r["T"] for r in results}):
            t = S[str(T)]
            print(f" T={T} C={sorted(set(t['C_selected']))} nu_pilot mean="
                  f"{np.mean(t['nu_pilot']):.2f}")
            for arm, v in t["arms"].items():
                print(f"   {arm:>9} ll={v['ternary_logloss_mean']:.4f} "
                      f"(beats const {v['seeds_beating_const_hist']}/{args.seeds}, "
                      f"margin {v['margin_vs_const_hist_mean']:+.4f} p={v['margin_vs_const_hist_p']:.3g}) "
                      f"acc={v['outcome_acc_mean']:.4f} pacc={v['decisive_pacc_mean']:.4f} "
                      f"nu={v['nu_mean']:.2f}[{v['nu_min']:.2f},{v['nu_max']:.2f}]")
            for n, c in t["contrasts"].items():
                print(f"   {n}: acc {c['outcome_acc_pp']:+.3f}pp p={c['outcome_acc_p']:.3g}; "
                      f"ll gain {c['logloss_gain']:+.4f} p={c['logloss_p']:.3g}; "
                      f"pacc {c['decisive_pacc_pp']:+.3f}pp p={c['decisive_pacc_p']:.3g}")


if __name__ == "__main__":
    main()
