"""Fit the tie parameters of Arena-55k, MultiPref and chess under the Rao-Kupper likelihood (Eq. 1).

Each fit is also reported under the Davidson form p+ = e^xi/d, p- = e^-xi/d, p0 = (nu-1)/d with
d = e^xi + e^-xi + nu - 1, on the same data, splits and seeds. The two forms agree at xi = 0.

Outputs: results/{arena55k,chess,multipref}_tie_parameter_fits_<timestamp>.json and related files.

Usage:
    python fit_tie_parameters.py --which all [--workers 8]
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "4"

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize, minimize_scalar

XI_CLIP = 30.0
MODELS = ("davidson", "rk")


# ----------------------------------------------------------------------------
# likelihoods
# ----------------------------------------------------------------------------
def davidson_logp(nu, xi):
    """Original code's model: columns [+, 0, -]; nu is the code's nu (= nu_D + 1)."""
    xi = np.clip(xi, -XI_CLIP, XI_CLIP)
    d = np.exp(xi) + np.exp(-xi) + nu - 1
    P = np.stack([np.exp(xi) / d, (nu - 1) / d, np.exp(-xi) / d], 1)
    return np.log(np.clip(P, 1e-12, 1))


def rk_logp(nu, xi):
    """Exact asymmetric Rao-Kupper (paper eq. (1)), columns [+, 0, -], log-space."""
    xi = np.clip(xi, -XI_CLIP, XI_CLIP)
    ln = np.log(nu)
    lp = xi - np.logaddexp(ln, xi)            # log p+
    lm = -np.logaddexp(0.0, xi + ln)          # log p-
    l0 = np.log(nu * nu - 1.0) + xi - np.logaddexp(ln, xi) - np.logaddexp(0.0, xi + ln)
    return np.stack([lp, l0, lm], 1)


LOGP = {"davidson": davidson_logp, "rk": rk_logp}


def nll(model, nu, xi, y):
    if nu <= 1.0:
        return 1e12
    L = LOGP[model](nu, xi)
    col = np.where(y == 1, 0, np.where(y == 0, 1, 2))
    return -L[np.arange(len(y)), col].sum()


def profile_nu(model, xi, y, xatol=1e-5):
    return float(minimize_scalar(lambda n: nll(model, n, xi, y), bounds=(1.0001, 500),
                                 method="bounded", options={"xatol": xatol}).x)


def joint_temp_nu(model, xi_raw, y):
    """Joint (temperature, nu) Nelder-Mead exactly as the original Arena-55k fit_rk."""
    def f(p):
        s, nu = np.exp(p[0]), 1.0 + np.exp(p[1])
        return nll(model, nu, s * xi_raw, y)
    res = minimize(f, x0=[0.0, 0.0], method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})
    return float(np.exp(res.x[0])), float(1.0 + np.exp(res.x[1])), float(res.fun)


def xi_star(nu):
    if nu <= 3:
        return 0.0
    t = 0.5 * ((nu - 3 / nu) + np.sqrt((nu - 3 / nu) ** 2 - 4))
    return float(np.log(t))


def env_record():
    import scipy
    import sklearn
    try:
        import datasets
        dv = datasets.__version__
    except Exception:  # pragma: no cover
        dv = None
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(
            os.path.abspath(__file__))).decode().strip()
    except Exception:
        head = None
    return {"python": sys.version, "executable": sys.executable,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "datasets": dv,
            "platform": platform.platform(),
            "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "git_head": head, "script": os.path.abspath(__file__),
            "timestamp": datetime.now().isoformat(),
            "device": "cpu"}


def ts_now():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------------------------------
# Arena-55k below-threshold control
# ----------------------------------------------------------------------------
NU_OFF = 6.0
RIDGE_C = 1.0
SPLIT_SEED = 0

_Z = None
_Y = None


def _lr_direction(idx, seed):
    from sklearn.linear_model import LogisticRegression
    z, y = _Z[idx], _Y[idx]
    dec = y != 0
    lr = LogisticRegression(C=RIDGE_C, fit_intercept=False, max_iter=2000,
                            random_state=seed)
    lr.fit(z[dec], (y[dec] == 1).astype(int))
    return lr.coef_[0]


def _evaluate(model, theta, nu, test):
    xi = np.clip(_Z[test] @ theta, -XI_CLIP, XI_CLIP)
    y = _Y[test]
    L = LOGP[model](nu, xi)
    pred = np.array([1, 0, -1])[L.argmax(1)]
    dec = y != 0
    return {"outcome_acc": float((pred == y).mean()),
            "decisive_pacc": float((np.sign(xi[dec]) == y[dec]).mean()),
            "ternary_logloss": float(nll(model, nu, xi, y) / len(y))}


def _arena_cell(args):
    """One (T, seed) cell, both likelihoods, RNG stream identical to original."""
    T, seed, pool, test = args
    n_pilot = min(2000, T // 3)
    n_batch = T - n_pilot
    rng = np.random.RandomState(1000 + seed)
    pilot = rng.choice(pool, n_pilot, replace=False)
    rest = np.setdiff1d(pool, pilot)
    th_dir = _lr_direction(pilot, seed)
    xi_raw = _Z[pilot] @ th_dir
    cal = {m: joint_temp_nu(m, xi_raw, _Y[pilot]) for m in MODELS}
    uniform = rng.choice(rest, n_batch, replace=False)
    row = {"T": T, "seed": seed, "nu_pilot": {}, "temp_pilot": {}, "arms": {},
           "pilot_nll": {}, "offband_overlap_frac": None}
    fits = {}  # cache LR direction by (sorted idx hash)
    sel_off = {}
    for m in MODELS:
        s, nu, fun = cal[m]
        row["nu_pilot"][m] = nu
        row["temp_pilot"][m] = s
        row["pilot_nll"][m] = fun / n_pilot
        xi_abs = np.abs(_Z[rest] @ (s * th_dir))
        sel = {"uniform": uniform,
               "zero_band": rest[np.argsort(xi_abs)[:n_batch]],
               "off_band": rest[np.argsort(np.abs(xi_abs - xi_star(NU_OFF)))[:n_batch]]}
        sel_off[m] = set(sel["off_band"].tolist())
        row["arms"][m] = {}
        for arm, idx in sel.items():
            tr = np.concatenate([pilot, idx])
            key = hashlib.md5(np.sort(tr).tobytes()).hexdigest()
            if key not in fits:
                fits[key] = _lr_direction(tr, seed)
            th = fits[key]
            s2, nu2, _ = joint_temp_nu(m, _Z[tr] @ th, _Y[tr])
            r = _evaluate(m, s2 * th, nu2, test)
            r["nu_fit"] = nu2
            r["temp_fit"] = s2
            r["n_train"] = int(len(tr))
            row["arms"][m][arm] = r
    row["offband_overlap_frac"] = len(sel_off["davidson"] & sel_off["rk"]) / n_batch
    print(f"T={T} seed={seed} " + " | ".join(
        f"{m}: nu_p={row['nu_pilot'][m]:.2f} " + " ".join(
            f"{a}:{r['outcome_acc']:.4f}" for a, r in row["arms"][m].items())
        for m in MODELS) + f" | off-band overlap {row['offband_overlap_frac']:.2f}",
        flush=True)
    return row


def run_arena(args):
    global _Z, _Y
    from datasets import load_dataset
    f = np.load(args.feats, allow_pickle=True)
    z, y = f["z"], f["y"].astype(int)
    ds = load_dataset("lmarena-ai/arena-human-preference-55k")["train"]
    ph = np.array([hashlib.md5(str(r["prompt"]).encode()).hexdigest() for r in ds])
    keep = np.isfinite(z).all(1) & (np.linalg.norm(z, axis=1) > 1e-6)
    z, y, ph = z[keep], y[keep], ph[keep]
    print(f"pairs kept {len(z)} (dropped {int((~keep).sum())}); tie fraction {(y == 0).mean():.3f}")
    groups = np.unique(ph)
    gperm = np.random.RandomState(SPLIT_SEED).permutation(len(groups))
    n_h, n_p = int(0.3 * len(groups)), int(0.5 * len(groups))
    gset = {g: ("hist" if i < n_h else "pool" if i < n_h + n_p else "test")
            for i, g in enumerate(groups[gperm])}
    part = np.array([gset[g] for g in ph])
    hist, pool, test = (np.where(part == s)[0] for s in ("hist", "pool", "test"))
    print(f"hist {len(hist)}  pool {len(pool)}  test {len(test)}")
    _Z, _Y = z, y

    # history block: shared LR direction, both calibrations
    th_dir = _lr_direction(hist, 0)
    xi_raw_h = z[hist] @ th_dir
    out = {"env": env_record(), "split": {"hist": len(hist), "pool": len(pool),
                                          "test": len(test), "kept": int(len(z)),
                                          "tie_fraction": float((y == 0).mean())},
           "nu_off": NU_OFF, "xi_off": xi_star(NU_OFF), "history": {}, "results": [],
           "contrasts": {}, "bh_primary": {}}
    for m in MODELS:
        s, nu, fun = joint_temp_nu(m, xi_raw_h, y[hist])
        th = s * th_dir
        ev = _evaluate(m, th, nu, test)
        xi_t = z[test] @ th
        # cross-evaluation: each calibrated (theta, nu) scored under both likelihoods
        out["history"][m] = {"nu": nu, "temperature": s, "history_nll_per_pair": fun / len(hist),
                             "test": ev, "implied_tie_rate_at_zero": (nu - 1) / (nu + 1),
                             "xi_star_at_nu": xi_star(nu),
                             "test_abs_margin_quantiles": [float(q) for q in np.percentile(
                                 np.abs(xi_t), [10, 25, 50, 75, 90])]}
        print(f"history [{m}] nu_hat = {nu:.3f} temp = {s:.4f} "
              f"(below 3: {nu < 3}); test {ev}")
    # empirical tie rate in the smallest-|xi| decile of the history block (model-free check)
    for m in MODELS:
        xi_h = np.abs(xi_raw_h * out["history"][m]["temperature"])
        lo = xi_h <= np.percentile(xi_h, 10)
        out["history"][m]["history_tie_rate_smallest_decile"] = float((y[hist][lo] == 0).mean())
        out["history"][m]["history_tie_rate_smallest_decile_n"] = int(lo.sum())
    # decisive odds slope check at xi = 0: RK has d log(p+/p-)/dxi = 2nu/(nu+1), Davidson 2
    out["history"]["rk"]["decisive_odds_slope_at_zero"] = 2 * out["history"]["rk"]["nu"] / (
        out["history"]["rk"]["nu"] + 1)
    out["history"]["davidson"]["decisive_odds_slope_at_zero"] = 2.0

    cells = [(T, seed, pool, test) for T in args.Ts for seed in range(args.seeds)]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers) as p:
            rows = p.map(_arena_cell, cells, chunksize=1)
    else:
        rows = [_arena_cell(c) for c in cells]
    rows.sort(key=lambda r: (r["T"], r["seed"]))
    out["results"] = rows

    for m in MODELS:
        out["contrasts"][m] = {}
        fam = []
        for T in args.Ts:
            rs = [r for r in rows if r["T"] == T]
            for a, b, tag in (("zero_band", "off_band", "primary"),
                              ("zero_band", "uniform", "secondary")):
                g = [100 * (r["arms"][m][a]["outcome_acc"] - r["arms"][m][b]["outcome_acc"])
                     for r in rs]
                t, p = st.ttest_1samp(g, 0)
                out["contrasts"][m][f"T{T}:{a}-vs-{b}"] = dict(
                    mean_pp=float(np.mean(g)), p=float(p), n=len(g), family=tag)
                fam.append((f"T{T}:{a}-{b}", tag, float(np.mean(g)), float(p)))
                print(f"  [{m}] T={T:>6} {a:>9} - {b:<9} {np.mean(g):+.3f}pp (p={p:.4f}, {tag})")
            for a, b in (("zero_band", "off_band"), ("zero_band", "uniform")):
                g = [r["arms"][m][b]["ternary_logloss"] - r["arms"][m][a]["ternary_logloss"]
                     for r in rs]
                t, p = st.ttest_1samp(g, 0)
                out["contrasts"][m][f"T{T}:{a}-vs-{b}:logloss"] = dict(mean=float(np.mean(g)), p=float(p))
        prim = sorted([x for x in fam if x[1] == "primary"], key=lambda x: x[3])
        k = len(prim)
        out["bh_primary"][m] = [dict(name=n, mean_pp=mu, p=p, bh_sig=bool(p <= 0.05 * (i + 1) / k))
                                for i, (n, _, mu, p) in enumerate(prim)]
        nus = [r["nu_pilot"][m] for r in rows]
        out["contrasts"][m]["nu_pilot_range"] = [float(min(nus)), float(max(nus))]
        out["contrasts"][m]["nu_pilot_by_T"] = {
            str(T): [r["nu_pilot"][m] for r in rows if r["T"] == T] for T in args.Ts}
    path = f"results/arena55k_tie_parameter_fits_{ts_now()}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    return out


# ----------------------------------------------------------------------------
# Arena-55k strength-based check
# ----------------------------------------------------------------------------
def run_arena_heavytie(args):
    from datasets import load_dataset
    ds = load_dataset("lmarena-ai/arena-human-preference-55k", split="train")
    n = len(ds)
    model_a = np.array(ds["model_a"])
    model_b = np.array(ds["model_b"])
    win_a = np.array(ds["winner_model_a"], dtype=int)
    win_b = np.array(ds["winner_model_b"], dtype=int)
    win_tie = np.array(ds["winner_tie"], dtype=int)
    assert (win_a + win_b + win_tie == 1).all()
    wins, plays = defaultdict(float), defaultdict(int)
    for i in range(n):
        wins[model_a[i]] += win_a[i] + 0.5 * win_tie[i]
        plays[model_a[i]] += 1
        wins[model_b[i]] += win_b[i] + 0.5 * win_tie[i]
        plays[model_b[i]] += 1
    score = {m: wins[m] / plays[m] for m in wins}
    margins = np.abs([score[a] - score[b] for a, b in zip(model_a, model_b)])
    mask_tiny = margins < 0.02
    p_tie_zero = float(win_tie[mask_tiny].mean())
    nu_zero = (1 + p_tie_zero) / (1 - p_tie_zero)

    def logit(p, eps=1e-6):
        return float(np.log((p + eps) / (1 - p + eps)))
    u = np.array([logit(score[a]) - logit(score[b]) for a, b in zip(model_a, model_b)])
    y = np.where(win_a == 1, 1, np.where(win_b == 1, -1, 0))
    out = {"env": env_record(), "n": int(n), "n_models": len(score),
           "tie_fraction": float(win_tie.mean()),
           "slab": {"n": int(mask_tiny.sum()), "p_tie": p_tie_zero, "nu_hat": nu_zero,
                    "note": "model-free: Davidson and Rao-Kupper agree at xi = 0"},
           "global_mle": {}}
    for m in MODELS:
        # original used minimize_scalar(bracket=(1.01, 2.0, 10.0)) (Brent); use the
        # same call for davidson to reproduce, and the same for rk
        res = minimize_scalar(lambda nu: nll(m, nu, u, y) if nu >= 1.0001 else 1e10,
                              bracket=(1.01, 2.0, 10.0))
        res_b = profile_nu(m, u, y, xatol=1e-6)
        out["global_mle"][m] = {"nu_hat": float(res.x), "nu_hat_bounded": res_b,
                                "nll_per_pair": float(res.fun) / n}
        print(f"[{m}] strength-based global MLE nu = {res.x:.4f} (bounded {res_b:.4f}); "
              f"slab nu = {nu_zero:.3f}")
    path = f"results/arena55k_tie_rate_proxy_{ts_now()}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    return out


# ----------------------------------------------------------------------------
# MultiPref per-axis gate
# ----------------------------------------------------------------------------
AXES = ("overall_pref", "helpful_pref", "truthful_pref", "harmless_pref")
RANK = 64
T_BATCH = 2000
G_SEED = 0
N_BOOT = 500
N_STAB = 5


def _gate_fit(zp, y, seed, c=1.0):
    from sklearn.linear_model import LogisticRegression
    dec = y != 0
    lr = LogisticRegression(C=c, fit_intercept=False, max_iter=2000, random_state=seed)
    lr.fit(zp[dec], (y[dec] == 1).astype(int))
    theta = lr.coef_[0]
    xi = zp @ theta
    # original: 3 alternating iterations that do not change theta -> profile once
    return theta, {m: profile_nu(m, xi, y) for m in MODELS}


def run_multipref_gate(args):
    from datasets import load_dataset
    f = np.load(args.mp_feats, allow_pickle=True)
    z, cid, pid = f["z"], f["comparison_id"], f["prompt_id"]
    finite = np.isfinite(z).all(axis=1)
    nondeg = np.linalg.norm(np.nan_to_num(z), axis=1) > 1e-6
    keep = finite & nondeg
    print(f"pairs: {len(z)}  non-finite {(~finite).sum()}  degenerate {(finite & ~nondeg).sum()}  kept {keep.sum()}")
    z, cid, pid = z[keep], cid[keep], pid[keep]
    ds = load_dataset("allenai/multipref")["train"]
    row_by_cid = {r["comparison_id"]: r for r in ds}
    rng = np.random.RandomState(G_SEED)
    prompts = np.unique(pid)
    perm = rng.permutation(len(prompts))
    n_hist, n_pool = int(0.4 * len(prompts)), int(0.4 * len(prompts))
    hist_p = set(prompts[perm[:n_hist]])
    pool_p = set(prompts[perm[n_hist:n_hist + n_pool]])
    part = np.array(["hist" if p in hist_p else "pool" if p in pool_p else "test" for p in pid])
    zh = z[part == "hist"]
    _, _, Vt = np.linalg.svd(zh - 0, full_matrices=False)
    P = Vt[:RANK].T
    zp = z @ P
    out = {"env": env_record(), "feats": args.mp_feats, "rank": RANK, "t_batch": T_BATCH, "axes": {}}
    for ax in AXES:
        ys, rows_idx = [], []
        for i, c in enumerate(cid):
            r = row_by_cid[c]
            for a in r["normal_worker_annotations"] + r["expert_worker_annotations"]:
                v = a[ax]
                ys.append(0 if v == "Tie" else (1 if v.startswith("A") else -1))
                rows_idx.append(i)
        ys, rows_idx = np.array(ys), np.array(rows_idx)
        pt = part[rows_idx]
        theta, nus = _gate_fit(zp[rows_idx[pt == "hist"]], ys[pt == "hist"], G_SEED)
        hp = pid[rows_idx[pt == "hist"]]
        uniq = np.unique(hp)
        xi_h = zp[rows_idx[pt == "hist"]] @ theta
        y_h = ys[pt == "hist"]
        boots = {m: [] for m in MODELS}
        for _ in range(N_BOOT):          # same draw stream as the original
            take = rng.choice(len(uniq), len(uniq))
            msk = np.isin(hp, uniq[take])
            for m in MODELS:
                boots[m].append(profile_nu(m, xi_h[msk], y_h[msk], xatol=1e-4))
        stab = {m: [] for m in MODELS}
        for s in range(N_STAB):
            sub = np.random.RandomState(s).rand((pt == "hist").sum()) < 0.8
            _, nus_s = _gate_fit(zp[rows_idx[pt == "hist"]][sub], y_h[sub], s)
            for m in MODELS:
                stab[m].append(nus_s[m])
        pool_i = np.unique(rows_idx[pt == "pool"])
        xi_pool = np.abs(zp[pool_i] @ theta)
        xi_t = zp[rows_idx[pt == "test"]] @ theta
        y_t = ys[pt == "test"]
        freq = np.array([(y_t == v).mean() for v in (1, 0, -1)])
        ll_base = -np.mean(np.log(np.clip(np.where(y_t == 1, freq[0], np.where(y_t == 0, freq[1], freq[2])), 1e-12, 1)))
        rec = {"n_hist_annotations": int((pt == "hist").sum()), "pool_pairs": int(len(pool_i)),
               "test_logloss_freq_baseline": float(ll_base),
               "history_max_abs_margin": float(np.abs(xi_h).max()),
               "history_tie_rate_smallest_decile": float((y_h[np.abs(xi_h) <= np.percentile(np.abs(xi_h), 10)] == 0).mean()),
               "models": {}}
        for m in MODELS:
            nu = nus[m]
            lo, hi = np.percentile(boots[m], [2.5, 97.5])
            xs = xi_star(nu)
            n_peak = int(((xi_pool > 0.5 * xs) & (xi_pool < 1.5 * xs)).sum()) if xs > 0 else 0
            n_zero = int((xi_pool < (xs if xs > 0 else np.median(xi_pool))).sum())
            ll_model = nll(m, nu, xi_t, y_t) / len(y_t)
            above = nu > 3 and lo > 3
            support_ok = (not above) or n_peak >= T_BATCH
            verdict = ("RUN (above threshold, peak band can fill the batch, model beats frequency baseline)"
                       if above and support_ok and ll_model < ll_base else
                       "NO-RUN" + ("" if above else " (not above threshold with CI)")
                       + ("" if support_ok else " (peak support short)")
                       + ("" if ll_model < ll_base else " (no held-out calibration gain)"))
            rec["models"][m] = {"nu_hat": nu, "nu_ci95": [float(lo), float(hi)],
                                "nu_stability_seeds": [float(v) for v in stab[m]],
                                "xi_star": xs, "n_pool_near_peak": n_peak,
                                "n_pool_below_peak": n_zero,
                                "history_nll_per_annotation": float(nll(m, nu, xi_h, y_h) / len(y_h)),
                                "test_logloss_model": float(ll_model),
                                "beats_baseline": bool(ll_model < ll_base),
                                "implied_tie_rate_at_zero": (nu - 1) / (nu + 1),
                                "verdict": verdict}
            print(f"{ax:<14} [{m:<8}] nu {nu:7.2f} [{lo:.2f},{hi:.2f}] stab {min(stab[m]):.2f}-{max(stab[m]):.2f}  "
                  f"xi* {xs:.2f}  near-peak {n_peak}  ll {ll_model:.4f} vs {ll_base:.4f} -> {verdict}")
        out["axes"][ax] = rec
    path = f"results/multipref_acquisition_pools_{ts_now()}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    return out


# ----------------------------------------------------------------------------
# MultiPref generator-identity MLE (measure_multipref_ties.py)
# ----------------------------------------------------------------------------
def run_multipref_ties(args):
    from datasets import load_dataset
    ds = load_dataset("allenai/multipref")["train"]
    rows = list(ds)
    same = [r for r in rows if r["model_a"] == r["model_b"]]

    def annotations(r):
        return r["normal_worker_annotations"] + r["expert_worker_annotations"]

    def nu_of(f):
        return (1 + f) / (1 - f)

    out = {"env": env_record(), "n_pairs": len(rows), "n_same_model_pairs": len(same), "axes": {}}
    rng = np.random.RandomState(0)
    for ax in AXES:
        cnt = Counter(a[ax] for r in rows for a in annotations(r))
        n_ann = sum(cnt.values())
        per_pair = [[int(a[ax] == "Tie") for a in annotations(r)] for r in same]
        flat = [v for p in per_pair for v in p]
        f_slab = float(np.mean(flat))
        boots = []
        for _ in range(2000):
            idx = rng.randint(0, len(per_pair), len(per_pair))
            boots.append(np.mean([v for i in idx for v in per_pair[i]]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wins, plays = defaultdict(float), defaultdict(int)
        obs = []
        for r in rows:
            for a in annotations(r):
                v = a[ax]
                o = 0 if v == "Tie" else (+1 if v.startswith("A") else -1)
                obs.append((r["model_a"], r["model_b"], o))
                wins[r["model_a"]] += (o == 1) + 0.5 * (o == 0)
                wins[r["model_b"]] += (o == -1) + 0.5 * (o == 0)
                plays[r["model_a"]] += 1
                plays[r["model_b"]] += 1
        score = {m: wins[m] / plays[m] for m in plays}

        def logit(p, eps=1e-6):
            return float(np.log((p + eps) / (1 - p + eps)))
        u = np.array([logit(score[a]) - logit(score[b]) for a, b, _ in obs])
        o = np.array([x[2] for x in obs])
        rec = {"tie_fraction_all": cnt["Tie"] / n_ann,
               "slab": {"tie_rate": f_slab, "ci95": [float(lo), float(hi)], "nu_hat": nu_of(f_slab),
                        "nu_ci95": [nu_of(lo), nu_of(hi)], "n_annotations": len(flat),
                        "note": "model-free: Davidson and Rao-Kupper agree at xi = 0"},
               "generator_mle": {}}
        for m in MODELS:
            nu = profile_nu(m, u, o, xatol=1e-6)
            rec["generator_mle"][m] = {"nu": nu, "nll_per_annotation": float(nll(m, nu, u, o) / len(o)),
                                       "regime": ("split peaks (nu > 3)" if min(rec["slab"]["nu_hat"], nu) > 3
                                                  else "zero-centered (nu < 3)" if max(rec["slab"]["nu_hat"], nu) < 3
                                                  else "straddles nu = 3 across estimators")}
            print(f"{ax:<14} [{m:<8}] slab nu {rec['slab']['nu_hat']:6.2f}  MLE nu {nu:7.3f} -> {rec['generator_mle'][m]['regime']}")
        out["axes"][ax] = rec
    path = f"results/multipref_tie_parameter_fits_{ts_now()}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    return out


# ----------------------------------------------------------------------------
# Chess: strength-based global fit of the tie parameter
# ----------------------------------------------------------------------------
def run_chess_heavytie(args):
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    cache = None
    local_path = hf_hub_download(repo_id="Q-bert/Elite-Chess-Games",
                                 filename="data/train-00000-of-00001.parquet",
                                 repo_type="dataset", cache_dir=cache)
    df = pq.read_table(local_path, columns=["white_player", "black_player", "result"]).to_pandas()
    df = df.dropna(subset=["white_player", "black_player"]).copy()
    df = df[df["result"].isin(["1-0", "0-1", "1/2-1/2", "\u00bd-\u00bd"])].copy()
    df.loc[df["result"] == "\u00bd-\u00bd", "result"] = "1/2-1/2"
    win_a = (df["result"] == "1-0").astype(int).values
    win_b = (df["result"] == "0-1").astype(int).values
    win_t = (df["result"] == "1/2-1/2").astype(int).values
    model_a, model_b = df["white_player"].values, df["black_player"].values

    def logit(p, eps=1e-6):
        return float(np.log((p + eps) / (1 - p + eps)))

    def block(ma, mb, wa, wb, wt):
        wins, plays = defaultdict(float), defaultdict(int)
        for i in range(len(wa)):
            wins[ma[i]] += wa[i] + 0.5 * wt[i]
            plays[ma[i]] += 1
            wins[mb[i]] += wb[i] + 0.5 * wt[i]
            plays[mb[i]] += 1
        score = {m: wins[m] / plays[m] for m in wins}
        margins = np.abs([score[a] - score[b] for a, b in zip(ma, mb)])
        tiny = margins < 0.02
        p0 = float(wt[tiny].mean())
        u = np.array([logit(score[a]) - logit(score[b]) for a, b in zip(ma, mb)])
        y = np.where(wa == 1, 1, np.where(wb == 1, -1, 0))
        rec = {"n": int(len(wa)), "players": len(score), "slab": {"n": int(tiny.sum()), "p_tie": p0,
               "nu_hat": (1 + p0) / (1 - p0), "note": "model-free"}, "global_mle": {}}
        for m in MODELS:
            res = minimize_scalar(lambda nu: nll(m, nu, u, y), bounds=(1.001, 50.0),
                                  method="bounded", options={"xatol": 1e-4})
            rec["global_mle"][m] = {"nu_hat": float(res.x), "nll_per_game": float(res.fun) / len(wa)}
        return rec

    out = {"env": env_record(), "full": block(model_a, model_b, win_a, win_b, win_t), "restricted": {}}
    print("chess full:", out["full"])
    counts = pd.concat([pd.Series(model_a), pd.Series(model_b)]).value_counts()
    for K in (3, 5, 10):
        keep = set(counts[counts >= K].index)
        sm = np.array([(a in keep) and (b in keep) for a, b in zip(model_a, model_b)])
        out["restricted"][f"K>={K}"] = block(model_a[sm], model_b[sm], win_a[sm], win_b[sm], win_t[sm])
        print(f"chess K>={K}:", out["restricted"][f"K>={K}"])
    path = f"results/chess_tie_parameter_fits_{ts_now()}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["all"],
                    choices=["all", "arena", "arena_heavytie", "multipref_gate", "multipref_ties", "chess_heavytie"])
    ap.add_argument("--Ts", type=int, nargs="+", default=[2000, 10000])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--feats", default="results/arena55k_feats_qwen.npz")
    ap.add_argument("--mp_feats", default="results/multipref_feats_qwen.npz")
    args = ap.parse_args()
    which = set(args.which)
    if "all" in which:
        which = {"arena_heavytie", "chess_heavytie", "multipref_ties", "multipref_gate", "arena"}
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if "arena_heavytie" in which:
        run_arena_heavytie(args)
    if "chess_heavytie" in which:
        run_chess_heavytie(args)
    if "multipref_ties" in which:
        run_multipref_ties(args)
    if "multipref_gate" in which:
        run_multipref_gate(args)
    if "arena" in which:
        run_arena(args)


if __name__ == "__main__":
    main()
