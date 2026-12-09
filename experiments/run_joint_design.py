#!/usr/bin/env python
"""Joint source and pair design on UltraFeedback truthfulness (adapted features).

Arms: deployment sampling, source-only importance-weighted design (Prop. 2), pair-only design within source,
the joint design of Eq. 17, and the joint design refit without weights. Deployment mixture
q = 0.2 pi + 0.8 delta_ultrachat; within-source priority sampling with inclusion-probability weights.
Outputs: results/robustness/bridge/.

Usage:
    python run_joint_design.py --Ts 2000 10000 --seeds 0 1 2
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, time

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))

SPLIT_SEED = 0            # the tie-protocol split seed (run_uf_ties.py)
RANK = 64                 # common design/fit space (exp_alloc_design.RANK)
RIDGE = 1e-4              # mean-loss ridge on theta, none on c
EPS_MIX = 0.1             # fixed epsilon for the joint arm
LAM = 0.8                 # deployment tilt (paper primary)
TARGET = "ultrachat"      # deployment target source (see record: design decision)
MIN_SOURCE_HIST = 500     # per-source outcome model needs this many history rows
ARMS = ("dep_sample", "src_iw", "pair_iw", "joint_hstar", "joint_unw")

# recorded block sizes of the adapted-mean (BT) tie run (provenance check)
EXPECTED_N = {"kept": 348311, "hist": 47303, "pool": 174205, "test": 69555}

ESTIMATOR_STATEMENT = (
    "Self-normalized (mean-one) importance-weighted ridge-penalized ternary "
    "Rao-Kupper MLE on the rank-64 projection: (theta,c) = argmin (1/n) sum_i "
    "wbar_i NLL_RK(y_i, z_i; theta, nu=1+exp(c)) + (1e-4/2)||theta||^2, "
    "wbar = w / mean(w), raw w_i = f_i / pi_i with f_i = q_k/N_k (deployment "
    "uniform within source) and pi_i = min(1, x_i/tau_k) the REALIZED priority-"
    "sampling inclusion probability (tau_k = (n_k+1)-th largest priority x/u in "
    "stratum k); dep_sample and joint_unw fit with w = 1. Evaluation: "
    "deployment-weighted per-source-mean ternary log loss / outcome accuracy on "
    "the untouched test block at the arm's own fitted (theta, nu); no separate "
    "temperature step (the joint MLE sets scale and tie parameter)."
)


# ===========================================================================
# Rao-Kupper likelihood (paper eq. (1)), parametrized nu = 1 + exp(c)
# ===========================================================================

def rk_logp3(xi, nu):
    """log p+, log p0, log p- at margin xi; stable log-domain forms."""
    xi = np.asarray(xi, float)
    ln = np.log(nu)
    la = np.logaddexp(ln, xi)         # log(nu + e^xi)
    lb = np.logaddexp(0.0, xi + ln)   # log(1 + nu e^xi)
    lp = xi - la
    lm = -lb
    l0 = np.log(nu * nu - 1.0) + xi - la - lb
    return lp, l0, lm


def rk_nll_rows(xi, y, nu):
    """Per-row ternary negative log likelihood; y in {+1, 0, -1}."""
    lp, l0, lm = rk_logp3(xi, nu)
    return -np.where(y == 1, lp, np.where(y == -1, lm, l0))


def rk_derivs(xi, nu):
    """Per-row derivative tables over the three outcomes (+, 0, -).

    Returns P (n,3) outcome probabilities, Gxi (n,3) = d log p_y / d xi,
    Gnu (n,3) = d log p_y / d nu.  Chain to the internal coordinate c
    (nu = 1 + e^c) is Gc = Gnu * (nu - 1).
    """
    xi = np.asarray(xi, float)
    ln = np.log(nu)
    s1 = expit(xi - ln)               # e^xi / (nu + e^xi)
    s2 = expit(xi + ln)               # nu e^xi / (1 + nu e^xi)
    lp, l0, lm = rk_logp3(xi, nu)
    P = np.stack([np.exp(lp), np.exp(l0), np.exp(lm)], 1)
    Gxi = np.stack([1.0 - s1, 1.0 - s1 - s2, -s2], 1)
    Gnu = np.stack([-(1.0 - s1) / nu,
                    2.0 * nu / (nu * nu - 1.0) - (1.0 - s1) / nu - s2 / nu,
                    -s2 / nu], 1)
    return P, Gxi, Gnu


def _y_col(y):
    """Column index into (+, 0, -) tables for labels in {+1, 0, -1}."""
    return np.where(y == 1, 0, np.where(y == 0, 1, 2))


def rk_objective_grad(params, Zr, y, w, ridge):
    """Mean weighted NLL + ridge on theta; analytic gradient in (theta, c)."""
    r = Zr.shape[1]
    theta, c = params[:r], params[r]
    nu = 1.0 + np.exp(c)
    xi = Zr @ theta
    n = len(y)
    nll = rk_nll_rows(xi, y, nu)
    obj = float(np.sum(w * nll) / n + 0.5 * ridge * theta @ theta)
    _, Gxi, Gnu = rk_derivs(xi, nu)
    cols = _y_col(y)
    rows = np.arange(n)
    gxi = Gxi[rows, cols]             # d log p_{y_i} / d xi_i
    gnu = Gnu[rows, cols]
    grad_theta = -(Zr.T @ (w * gxi)) / n + ridge * theta
    grad_c = float(-np.sum(w * gnu) * (nu - 1.0) / n)
    return obj, np.concatenate([grad_theta, [grad_c]])


def fit_rk_weighted(Zr, y, w=None, ridge=RIDGE, extra_inits=(), maxiter=500):
    """Weighted ternary RK MLE.  Weights are normalized to mean one here.

    Returns dict with theta (r,), c, nu, objective, converged, n_iter, and the
    mean-one weights actually used.
    """
    n, r = Zr.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be nonnegative with positive sum")
    wbar = w * (n / w.sum())
    p0_tie = max(float(np.mean(y == 0)), 1e-3)
    nu_mom = min(max((1.0 + p0_tie) / max(1.0 - p0_tie, 1e-6), 1.001), 50.0)
    c_mom = float(np.log(nu_mom - 1.0))
    inits = [np.concatenate([np.zeros(r), [c_mom]]),
             np.concatenate([np.zeros(r), [0.0]])]
    for e in extra_inits:
        inits.append(np.asarray(e, float))
    bounds = [(None, None)] * r + [(-10.0, 5.0)]
    best = None
    for x0 in inits:
        res = minimize(rk_objective_grad, x0, args=(Zr, y, wbar, ridge),
                       method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    theta, c = best.x[:r], float(best.x[r])
    return {"theta": theta, "c": c, "nu": float(1.0 + np.exp(c)),
            "objective": float(best.fun), "converged": bool(best.success),
            "n_iter": int(best.nit), "wbar": wbar}


# ===========================================================================
# Fisher / score algebra in the joint (theta, c) coordinate
# ===========================================================================

def fisher_row_terms(Zr, theta, nu, P_mix=None):
    """Per-row mixture second-moment terms of the score psi = [g z ; h].

    g_y = d log p_y / d xi and h_y = d log p_y / d c, both at (theta, nu); the
    outcome mixture is P_mix (defaults to the model's own probabilities at
    (theta, nu), giving the per-row FISHER information since the score has
    mean zero under its own model).  Returns per-row scalars
    (wxx, wxc, wcc, mg, mh):
      wxx = sum_y P g^2, wxc = sum_y P g h, wcc = sum_y P h^2,
      mg  = sum_y P g,   mh  = sum_y P h   (mean-score factors; zero rows
                                            when P_mix is the own model).
    """
    xi = Zr @ theta
    P, Gxi, Gnu = rk_derivs(xi, nu)
    Gc = Gnu * (nu - 1.0)
    Q = P if P_mix is None else P_mix
    wxx = np.sum(Q * Gxi * Gxi, 1)
    wxc = np.sum(Q * Gxi * Gc, 1)
    wcc = np.sum(Q * Gc * Gc, 1)
    mg = np.sum(Q * Gxi, 1)
    mh = np.sum(Q * Gc, 1)
    return wxx, wxc, wcc, mg, mh


def assemble_joint(Zr, wxx, wxc, wcc, row_w=None):
    """(r+1)x(r+1) matrix sum_i row_w_i * E[psi psi^T]_i / sum(row_w)."""
    n, r = Zr.shape
    rw = np.ones(n) if row_w is None else row_w
    s = rw.sum()
    A = np.zeros((r + 1, r + 1))
    A[:r, :r] = (Zr * (rw * wxx)[:, None]).T @ Zr / s
    tc = Zr.T @ (rw * wxc) / s
    A[:r, r] = tc
    A[r, :r] = tc
    A[r, r] = float(np.sum(rw * wcc) / s)
    return A


def fisher_q_matrix(Zr_hist, src_hist, q, theta, nu, ridge=0.0):
    """Deployment-weighted joint Fisher: sum_k q_k mean_{hist rows of k} F_i.

    F_i is the per-row expected score outer product under the model at
    (theta, nu) -- for a correctly differentiated likelihood this equals the
    expected negative Hessian at the same parameter (information identity),
    which is why it serves as the sensitivity A_q of the estimating equation.
    ridge > 0 adds ridge * I on the theta block only.
    """
    r = Zr_hist.shape[1]
    out = np.zeros((r + 1, r + 1))
    for k, qk in q.items():
        if qk <= 0:
            continue
        m = src_hist == k
        wxx, wxc, wcc, _, _ = fisher_row_terms(Zr_hist[m], theta, nu)
        out += qk * assemble_joint(Zr_hist[m], wxx, wxc, wcc)
    if ridge:
        out[:r, :r] += ridge * np.eye(r)
    return out


def a_hat_scores(Zr, P_mix, theta, nu, K):
    """Per-row a_hat_i = sum_y P_mix psi^T K psi, plus per-row E[psi] factors."""
    r = Zr.shape[1]
    K_tt, K_tc, K_cc = K[:r, :r], K[:r, r], float(K[r, r])
    wxx, wxc, wcc, mg, mh = fisher_row_terms(Zr, theta, nu, P_mix=P_mix)
    zKz = np.einsum("ij,jk,ik->i", Zr, K_tt, Zr)
    zKc = Zr @ K_tc
    a = wxx * zKz + 2.0 * wxc * zKc + wcc * K_cc
    return a, mg, mh, zKz, zKc


def centered_vk_trace(Zr, P_mix, theta, nu, K):
    """Appendix C.4 v_k for the uniform proposal: E_k[psi^T K psi] - mu^T K mu."""
    r = Zr.shape[1]
    a, mg, mh, _, _ = a_hat_scores(Zr, P_mix, theta, nu, K)
    mu_t = Zr.T @ mg / len(Zr)
    mu_c = float(np.mean(mh))
    mu = np.concatenate([mu_t, [mu_c]])
    return float(np.mean(a) - mu @ K @ mu)


def sandwich_cov(Zr, y, wbar, theta, nu, ridge=RIDGE):
    """Sandwich covariance matching fit_rk_weighted's estimating equation.

    A = (1/n) sum wbar_i F_i(theta, nu) + ridge I_theta  (Fisher bread: the
        per-row expected negative Hessian under the model at the FITTED
        parameter, plus the exact ridge curvature),
    B = (1/n) sum wbar_i^2 s_i s_i^T with s_i the OBSERVED score at the fitted
        parameter, Cov = A^{-1} B A^{-1} / n.
    """
    n, r = Zr.shape
    wxx, wxc, wcc, _, _ = fisher_row_terms(Zr, theta, nu)
    A = assemble_joint(Zr, wxx, wxc, wcc, row_w=wbar)   # already mean over sum w = n
    A = A * (wbar.sum() / n)
    A[:r, :r] += ridge * np.eye(r)
    xi = Zr @ theta
    _, Gxi, Gnu = rk_derivs(xi, nu)
    cols = _y_col(y)
    rows = np.arange(n)
    g = Gxi[rows, cols]
    h = Gnu[rows, cols] * (nu - 1.0)
    S = np.concatenate([Zr * g[:, None], h[:, None]], 1)   # observed scores
    Sw = S * wbar[:, None]
    B = Sw.T @ Sw / n
    Ainv = np.linalg.inv(A)
    return Ainv @ B @ Ainv / n


# ===========================================================================
# Sampling: quotas + within-stratum priority sampling, realized inclusion
# ===========================================================================

def quota_counts(mass, T, caps):
    """Integer quotas ~ mass * T, capped at caps, largest-remainder rounding.

    Iteratively fixes capped strata at their cap and redistributes the excess
    proportionally to the remaining mass.  Returns an int array summing to
    min(T, sum(caps)).
    """
    mass = np.asarray(mass, float).copy()
    caps = np.asarray(caps, int)
    if mass.sum() <= 0:
        raise ValueError("nonpositive total mass")
    n = np.zeros(len(mass), int)
    active = (mass > 0) & (caps > 0)
    remaining = int(min(T, caps.sum()))
    while remaining > 0 and active.any():
        alloc = mass * active
        alloc = alloc / alloc.sum() * remaining
        over = active & (alloc >= caps - n)
        if not over.any():
            # largest-remainder rounding on the active set
            base = np.floor(alloc).astype(int)
            short = remaining - int(base[active].sum())
            frac = np.where(active, alloc - base, -1.0)
            order = np.argsort(-frac)
            add = np.zeros(len(mass), int)
            for j in order[:max(short, 0)]:
                add[j] = 1
            n[active] += base[active] + add[active]
            # rounding may push a stratum over its cap by 1; repair
            spill = np.maximum(n - caps, 0)
            n -= spill
            remaining = int(min(T, caps.sum()) - n.sum())
            if remaining <= 0 or spill.sum() == 0:
                break
            active = active & (n < caps)
            continue
        n[over] = caps[over]
        remaining = int(min(T, caps.sum()) - n.sum())
        active = active & ~over
    return n


def priority_select(x, n_sel, u):
    """Priority sampling WOR within one stratum.

    x: positive sizes; u: iid U(0,1) per unit; select the n_sel largest
    priorities x/u.  Returns (selected local indices, realized inclusion
    probabilities pi = min(1, x/tau) with tau the (n_sel+1)-th priority;
    pi = 1 exactly when the whole stratum is taken).
    """
    N = len(x)
    if n_sel <= 0:
        return np.empty(0, int), np.empty(0)
    if n_sel >= N:
        return np.arange(N), np.ones(N)
    pr = x / u
    order = np.argsort(-pr)
    sel = order[:n_sel]
    tau = pr[order[n_sel]]
    pi = np.minimum(1.0, x[sel] / tau)
    return sel, pi


def build_arm_selection(arm, ks, q, f_by_src, a_by_src, ak_sqrt, idx_by_src,
                        u_by_src, T):
    """Selection + realized-inclusion weights for one arm at budget T.

    Returns dict: sel (global row indices), w_raw (aligned; None for
    unweighted arms), counts {source: n}, diag.
    """
    caps = np.array([len(idx_by_src[k]) for k in ks])
    if arm in ("dep_sample", "pair_iw"):
        masses = np.array([q[k] for k in ks])
    elif arm == "src_iw":
        masses = np.array([q[k] * ak_sqrt[k] for k in ks])
    elif arm in ("joint_hstar", "joint_unw"):
        # density(i) = (1-eps) f_i sqrt(a_i) / Z + eps f_i, source marginals
        Zc = sum(float(np.sum(f_by_src[k] * np.sqrt(a_by_src[k]))) for k in ks)
        masses = np.array([
            (1.0 - EPS_MIX) * float(np.sum(f_by_src[k] * np.sqrt(a_by_src[k]))) / Zc
            + EPS_MIX * q[k] for k in ks])
    else:
        raise ValueError(arm)
    counts = quota_counts(masses, T, caps)

    sel_all, w_all, pi_all = [], [], []
    for k, n_k in zip(ks, counts):
        if n_k == 0:
            continue
        idx = idx_by_src[k]
        f = f_by_src[k]
        if arm in ("dep_sample", "src_iw"):
            x = np.ones(len(idx))
        elif arm == "pair_iw":
            x = np.sqrt(a_by_src[k])
        else:
            Zc = sum(float(np.sum(f_by_src[j] * np.sqrt(a_by_src[j]))) for j in ks)
            x = (1.0 - EPS_MIX) * f * np.sqrt(a_by_src[k]) / Zc + EPS_MIX * f
        loc, pi = priority_select(x, int(n_k), u_by_src[k])
        sel_all.append(idx[loc])
        pi_all.append(pi)
        w_all.append(f[loc] / pi)
    sel = np.concatenate(sel_all)
    w_raw = np.concatenate(w_all)
    pi_cat = np.concatenate(pi_all)
    diag = {
        "counts": {k: int(c) for k, c in zip(ks, counts)},
        "capped_sources": [k for k, c, cap in zip(ks, counts, caps) if c == cap],
        "quota_masses": {k: float(m / masses.sum()) for k, m in zip(ks, masses)},
        "sum_w_raw": float(w_raw.sum()),
        "min_pi": float(pi_cat.min()), "frac_pi_one": float(np.mean(pi_cat >= 1.0)),
    }
    weighted = arm in ("src_iw", "pair_iw", "joint_hstar")
    return {"sel": sel, "w_raw": (w_raw if weighted else None), "diag": diag}


# ===========================================================================
# Evaluation
# ===========================================================================

def eval_deployment(Zr_test, y_test, src_test, q, theta, nu):
    """Deployment-weighted per-source-mean ternary log loss and accuracy."""
    xi = Zr_test @ theta
    nll = rk_nll_rows(xi, y_test, nu)
    lp, l0, lm = rk_logp3(xi, nu)
    pred = np.array([1, 0, -1])[np.stack([lp, l0, lm], 1).argmax(1)]
    correct = (pred == y_test).astype(float)
    ll_q = acc_q = 0.0
    per_src = {}
    for k, qk in q.items():
        m = src_test == k
        if not m.any():
            raise RuntimeError(f"deployment source {k} absent from test block")
        ll_k, acc_k = float(nll[m].mean()), float(correct[m].mean())
        per_src[k] = {"n": int(m.sum()), "logloss": ll_k, "acc": acc_k}
        ll_q += qk * ll_k
        acc_q += qk * acc_k
    unw = {"logloss": float(nll.mean()), "acc": float(correct.mean())}
    return {"q_logloss": float(ll_q), "q_acc": float(acc_q),
            "unweighted_test": unw, "per_source": per_src}


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ===========================================================================
# Data loading (byte-replication of the adapted-mean (BT) run_uf_ties.py pipeline)
# ===========================================================================

def load_data(feats_path, meta_path, split_path, hist_exclude_path,
              hist_max_prompts, log):
    meta = np.load(meta_path, allow_pickle=True)
    aspects = list(meta["aspects"])
    lab = meta["labels"][:, aspects.index("truthfulness")].astype(int)
    pid = meta["prompt_ids"].astype(int)
    src_all = meta["source"].astype(str)
    zm = np.load(feats_path, mmap_mode="r")
    if len(zm) != len(lab):
        raise RuntimeError("feature/meta length mismatch")

    norms = np.empty(len(zm), np.float32)
    for a in range(0, len(zm), 100_000):
        blk = np.asarray(zm[a:a + 100_000])
        norms[a:a + 100_000] = np.linalg.norm(blk, axis=1)
    finite = np.isfinite(norms)
    med = float(np.median(norms[finite & (norms > 0)]))
    tiny_thr = 0.01 * med                     # the recorded 'relative' rule
    keep = (lab != 9) & finite & (norms > tiny_thr)
    idx_keep = np.where(keep)[0]
    y = lab[idx_keep].copy()
    ph = pid[idx_keep].astype(str)
    src = src_all[idx_keep]
    # fixed random pair orientation, exactly as the recorded run
    flip = np.random.RandomState(SPLIT_SEED + 7).rand(len(zm)) < 0.5
    flip_keep = flip[idx_keep]
    y[flip_keep] *= -1
    log(f"kept {len(idx_keep)} rows (median norm {med:.2f}, thr {tiny_thr:.3g}); "
        f"tie fraction {(y == 0).mean():.3f}")

    sf = np.load(split_path, allow_pickle=True)
    smap = {str(int(p)): str(s) for p, s in zip(sf["pid"], sf["part"])}
    part = np.array([smap.get(g, "drop") for g in ph])
    hist, pool, test = (np.where(part == s)[0] for s in ("hist", "pool", "test"))
    ex = np.load(hist_exclude_path).astype(int).astype(str)
    hist = hist[~np.isin(ph[hist], ex)]
    if hist_max_prompts:
        hp = np.unique(ph[hist])
        hp = hp[np.random.RandomState(SPLIT_SEED + 1).permutation(len(hp))[:hist_max_prompts]]
        hist = hist[np.isin(ph[hist], hp)]
    n_obs = {"kept": len(idx_keep), "hist": len(hist), "pool": len(pool),
             "test": len(test)}
    if n_obs != EXPECTED_N:
        raise RuntimeError(f"block sizes {n_obs} != recorded {EXPECTED_N}; "
                           "the pipeline no longer replicates the recorded adapted-mean run")
    log(f"blocks match the recorded run: {n_obs}")

    def project(rows, U):
        out = np.empty((len(rows), U.shape[1]))
        raw_rows = idx_keep[rows]
        for a in range(0, len(rows), 50_000):
            rr = raw_rows[a:a + 50_000]
            blk = np.asarray(zm[rr]).astype(np.float64)
            blk[flip[rr]] *= -1.0
            out[a:a + 50_000] = blk @ U
        return out

    def hist_second_moment():
        d = zm.shape[1]
        S = np.zeros((d, d))
        raw_rows = idx_keep[hist]
        for a in range(0, len(hist), 20_000):
            blk = np.asarray(zm[raw_rows[a:a + 20_000]]).astype(np.float64)
            S += blk.T @ blk          # sign flips cancel in z z^T
        return S / len(hist)

    return {"y": y, "ph": ph, "src": src, "hist": hist, "pool": pool,
            "test": test, "project": project,
            "hist_second_moment": hist_second_moment, "n_obs": n_obs,
            "median_norm": med}


# ===========================================================================
# Main
# ===========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=os.path.join(HERE, "results/uf_ternary_qwen_adapted_bt_mean.npy"))
    ap.add_argument("--meta", default=os.path.join(HERE, "results/uf_ternary_qwen_meta.npz"))
    ap.add_argument("--split-file", default=os.path.join(HERE, "results/adapted_truthfulness/split_truthfulness.npz"))
    ap.add_argument("--hist-exclude-file", default=os.path.join(HERE, "results/adapted_truthfulness/rm_train_prompts.npy"))
    ap.add_argument("--hist-max-prompts", type=int, default=8000)
    ap.add_argument("--Ts", type=int, nargs="+", default=[2000, 10000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results/robustness/bridge"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    inputs = {"feats": args.feats, "meta": args.meta,
              "split_file": args.split_file,
              "hist_exclude_file": args.hist_exclude_file}
    provenance_inputs = {}
    for name, path in inputs.items():
        provenance_inputs[name] = {"path": os.path.abspath(path),
                                   "sha256": sha256_file(path),
                                   "bytes": os.path.getsize(path)}
        log(f"sha256[{name}] = {provenance_inputs[name]['sha256'][:16]}...")

    D = load_data(args.feats, args.meta, args.split_file,
                  args.hist_exclude_file, args.hist_max_prompts, log)
    y, src = D["y"], D["src"]
    hist, pool, test = D["hist"], D["pool"], D["test"]

    # ---- rank-64 common basis from the DISJOINT history block --------------
    S_hist = D["hist_second_moment"]()
    evals, evecs = np.linalg.eigh(S_hist)
    order = np.argsort(evals)[::-1][:RANK]
    U = evecs[:, order]
    log(f"rank-{RANK} history basis: top eigenvalue {evals[order[0]]:.3g}, "
        f"eigenvalue {RANK} = {evals[order[-1]]:.3g}")

    Zr_hist = D["project"](hist, U)
    Zr_pool = D["project"](pool, U)
    Zr_test = D["project"](test, U)
    y_hist, y_pool, y_test = y[hist], y[pool], y[test]
    src_hist, src_pool, src_test = src[hist], src[pool], src[test]
    log("projections done")

    # ---- deployment mixture -----------------------------------------------
    ks = sorted(np.unique(src_pool))
    N_by_src = {k: int((src_pool == k).sum()) for k in ks}
    pi_pool = {k: N_by_src[k] / len(src_pool) for k in ks}
    if args.target not in ks:
        raise RuntimeError(f"target {args.target} not among pool sources {ks}")
    q = {k: (1.0 - args.lam) * pi_pool[k] + args.lam * (1.0 if k == args.target else 0.0)
         for k in ks}
    log(f"deployment q = (1-{args.lam})*pi_pool + {args.lam}*delta[{args.target}]; "
        f"q_target = {q[args.target]:.4f}")

    # ---- history models (disjoint design block) ---------------------------
    fit_hist = fit_rk_weighted(Zr_hist, y_hist)
    th_h, nu_h, c_h = fit_hist["theta"], fit_hist["nu"], fit_hist["c"]
    log(f"pooled history fit: nu = {nu_h:.3f}, converged = {fit_hist['converged']}, "
        f"obj = {fit_hist['objective']:.4f}")
    warnings = []
    if not (3.0 < nu_h < 3.6):
        warnings.append(f"pooled history nu {nu_h:.3f} outside the recorded "
                        f"ballpark (record: 3.295 under the OOF-calibrated protocol)")
    src_models = {}
    hist_init = np.concatenate([th_h, [c_h]])
    for k in ks:
        m = src_hist == k
        if m.sum() >= MIN_SOURCE_HIST:
            fk = fit_rk_weighted(Zr_hist[m], y_hist[m], extra_inits=[hist_init])
            src_models[k] = {"theta": fk["theta"], "nu": fk["nu"],
                             "n_hist": int(m.sum()), "fallback_pooled": False,
                             "converged": fk["converged"]}
        else:
            src_models[k] = {"theta": th_h, "nu": nu_h, "n_hist": int(m.sum()),
                             "fallback_pooled": True, "converged": None}
        log(f"  source model {k:<18} n_hist = {src_models[k]['n_hist']:>6} "
            f"nu_k = {src_models[k]['nu']:.3f}"
            f"{' (pooled fallback)' if src_models[k]['fallback_pooled'] else ''}")

    # ---- K_hat_q and plug-in scores ---------------------------------------
    A_q = fisher_q_matrix(Zr_hist, src_hist, q, th_h, nu_h, ridge=RIDGE)
    W_q_ref = fisher_q_matrix(Zr_hist, src_hist, q, th_h, nu_h, ridge=0.0)
    A_inv = np.linalg.inv(A_q)
    K = A_inv @ W_q_ref @ A_inv
    log(f"K_hat_q built: tr(K) = {np.trace(K):.4g}, "
        f"cond(A_q) = {np.linalg.cond(A_q):.3g}")

    idx_by_src = {k: np.where(src_pool == k)[0] for k in ks}
    f_by_src = {k: np.full(N_by_src[k], q[k] / N_by_src[k]) for k in ks}
    a_by_src, ak_sqrt, a_floor_frac = {}, {}, {}
    for k in ks:
        Zk = Zr_pool[idx_by_src[k]]
        Pk, _, _ = rk_derivs(Zk @ src_models[k]["theta"], src_models[k]["nu"])
        a, _, _, _, _ = a_hat_scores(Zk, Pk, th_h, nu_h, K)
        floor = 1e-12 * max(float(np.median(a)), 1e-30)
        a_floor_frac[k] = float(np.mean(a < floor))
        a_by_src[k] = np.maximum(a, floor)
        # arm-2 plug-in a_k from HISTORY rows of source k (C.10 centered v_k)
        mh = src_hist == k
        Ph, _, _ = rk_derivs(Zr_hist[mh] @ src_models[k]["theta"], src_models[k]["nu"])
        vk = centered_vk_trace(Zr_hist[mh], Ph, th_h, nu_h, K)
        if vk <= 0:
            warnings.append(f"centered v_k for source {k} nonpositive ({vk:.3g}); "
                            "clipped to 1e-12")
            vk = 1e-12
        ak_sqrt[k] = float(np.sqrt(vk))
    log("plug-in scores a_hat computed on pool candidates; "
        f"a_k (arm 2): { {k: round(ak_sqrt[k]**2, 4) for k in ks} }")

    # ---- run cells ---------------------------------------------------------
    per_seed = []
    for seed in args.seeds:
        u_all = np.random.RandomState(7000 + seed).rand(len(Zr_pool))
        u_by_src = {k: u_all[idx_by_src[k]] for k in ks}
        for T in args.Ts:
            cell = {"seed": int(seed), "T": int(T), "arms": {}}
            joint_rows = None
            for arm in ARMS:
                t_arm = time.time()
                if arm == "joint_unw":
                    sel, w_raw, diag = joint_rows
                else:
                    b = build_arm_selection(arm, ks, q, f_by_src, a_by_src,
                                            ak_sqrt, idx_by_src, u_by_src, T)
                    sel, w_raw, diag = b["sel"], b["w_raw"], b["diag"]
                    if arm == "joint_hstar":
                        joint_rows = (sel, w_raw, diag)
                if arm in ("dep_sample", "joint_unw"):
                    w_used = None
                else:
                    w_used = w_raw
                Zs, ys = Zr_pool[sel], y_pool[sel]
                fit = fit_rk_weighted(Zs, ys, w=w_used, extra_inits=[hist_init])
                wbar = fit["wbar"]
                ev = eval_deployment(Zr_test, y_test, src_test, q,
                                     fit["theta"], fit["nu"])
                cov = sandwich_cov(Zs, ys, wbar, fit["theta"], fit["nu"])
                W_arm = fisher_q_matrix(Zr_hist, src_hist, q,
                                        fit["theta"], fit["nu"], ridge=0.0)
                pred_var = 0.5 * float(np.sum(W_arm * cov))
                pred_var_ref = 0.5 * float(np.sum(W_q_ref * cov))
                ess = float(wbar.sum() ** 2 / (np.square(wbar).sum() * len(wbar)))
                rec = {
                    "n_batch": int(len(sel)),
                    "selection_sha256": hashlib.sha256(
                        np.sort(sel).astype(np.int64).tobytes()).hexdigest(),
                    "weighted_fit": bool(w_used is not None),
                    "diag": diag,
                    "fit": {"nu": fit["nu"], "converged": fit["converged"],
                            "n_iter": fit["n_iter"], "objective": fit["objective"],
                            "theta_norm": float(np.linalg.norm(fit["theta"]))},
                    "batch_tie_frac": float((ys == 0).mean()),
                    "endpoints": {
                        "q_logloss": ev["q_logloss"], "q_acc": ev["q_acc"],
                        "ess_frac": ess,
                        "max_w_norm": float(wbar.max()),
                        "pred_deploy_var": pred_var,
                        "pred_deploy_var_at_ref": pred_var_ref,
                    },
                    "unweighted_test": ev["unweighted_test"],
                    "per_source_test": ev["per_source"],
                }
                cell["arms"][arm] = rec
                log(f"seed {seed} T {T} {arm:<12} q_ll = {ev['q_logloss']:.4f} "
                    f"q_acc = {ev['q_acc']:.4f} ess = {ess:.3f} "
                    f"maxw = {wbar.max():.2f} predvar = {pred_var:.3e} "
                    f"[{time.time() - t_arm:.0f}s]")
                if not fit["converged"]:
                    warnings.append(f"seed {seed} T {T} {arm}: optimizer did not "
                                    f"report convergence (n_iter {fit['n_iter']})")
            assert cell["arms"]["joint_unw"]["selection_sha256"] == \
                cell["arms"]["joint_hstar"]["selection_sha256"]
            per_seed.append(cell)

    # ---- summary -----------------------------------------------------------
    summary = {}
    for T in args.Ts:
        rows = [c for c in per_seed if c["T"] == T]
        tab = {}
        for arm in ARMS:
            vals = {}
            for key in ("q_logloss", "q_acc", "ess_frac", "max_w_norm",
                        "pred_deploy_var"):
                v = [r["arms"][arm]["endpoints"][key] for r in rows]
                vals[key] = {"mean": float(np.mean(v)), "min": float(np.min(v)),
                             "max": float(np.max(v)), "n_seeds": len(v)}
            tab[arm] = vals
        contrasts = {}
        for a in ARMS:
            for b in ARMS:
                if a >= b:
                    continue
                for key in ("q_logloss", "q_acc"):
                    d = [r["arms"][a]["endpoints"][key]
                         - r["arms"][b]["endpoints"][key] for r in rows]
                    contrasts[f"{a}-minus-{b}/{key}"] = {
                        "mean": float(np.mean(d)), "per_seed": [float(x) for x in d]}
        summary[str(T)] = {"per_arm": tab, "contrasts_descriptive": contrasts}

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                           cwd=HERE, text=True).strip()
    except Exception as e:
        git_head = f"unavailable ({e})"
    import scipy, sklearn
    out = {
        "script": os.path.basename(__file__),
        "experiment": "joint-design bridge (analysis plan fixed "
                      "before implementation)",
        "estimator_statement": ESTIMATOR_STATEMENT,
        "design_statement": {
            "deployment_mixture": f"q = (1-{args.lam})*pi_pool + "
                                  f"{args.lam}*delta[{args.target}]; deployment "
                                  "uniform within source, f_i = q_k/N_k over "
                                  "pool candidates",
            "q": {k: float(v) for k, v in q.items()},
            "pi_pool": {k: float(v) for k, v in pi_pool.items()},
            "N_pool_by_source": N_by_src,
            "rank": RANK, "ridge_theta_meanloss": RIDGE, "eps_mix": EPS_MIX,
            "basis": "top-64 eigenvectors of the history-block second moment "
                     "(sign flips cancel); shared by design and every final fit",
            "K_hat_q": "A_q^{-1} W_q A_q^{-1}; A_q = sum_k q_k * "
                       "mean_{hist rows of k} Fisher_row(theta_hist, nu_hist) + "
                       "ridge*I_theta (sensitivity of the penalized estimating "
                       "equation; per-row Fisher = expected score outer product "
                       "= expected negative Hessian under the model at the same "
                       "parameter); W_q = the same sum WITHOUT ridge (the "
                       "evaluation risk is unpenalized). History block only.",
            "a_hat": "a_i = sum_y Phat_k(y|z_i) psi_i(y)^T K_hat_q psi_i(y); "
                     "psi at pooled history parameters; Phat_k per-source "
                     "history RK fit (pooled fallback below "
                     f"{MIN_SOURCE_HIST} rows); candidate labels never enter",
            "arm2_ak": "C.10 centered v_k for the uniform proposal, from "
                       "history rows of source k: mean_i a_i - mu_k^T K mu_k",
            "sampling": "without-replacement priority sampling within source "
                        "at fixed quotas; realized inclusion pi_i = "
                        "min(1, x_i/tau_k); weights f_i/pi_i (Horvitz-Thompson "
                        "under the realized threshold, Imberg et al. 2020 "
                        "eq. 3); uniforms shared across arms and budgets "
                        "within a seed (common random numbers)",
            "joint_arm_stratification": "fixed-stratum specialization "
                                        "(Appendix C.4): source quotas = rounded "
                                        "marginal of the mixed density, not "
                                        "iid source draws",
        },
        "config": {"Ts": args.Ts, "seeds": args.seeds, "lam": args.lam,
                   "target": args.target, "hist_max_prompts": args.hist_max_prompts,
                   "min_source_hist": MIN_SOURCE_HIST, "arms": list(ARMS),
                   "tag": args.tag},
        "provenance": {
            "inputs": provenance_inputs,
            "git_head": git_head,
            "python": sys.executable, "python_version": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "blas_threads": {k: os.environ.get(k) for k in
                             ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                              "OMP_NUM_THREADS")},
            "argv": sys.argv,
            "elapsed_sec": time.time() - t0,
        },
        "n_obs": D["n_obs"],
        "history": {"nu_pooled": nu_h, "objective": fit_hist["objective"],
                    "converged": fit_hist["converged"],
                    "theta_norm": float(np.linalg.norm(th_h)),
                    "source_models": {k: {kk: vv for kk, vv in v.items()
                                          if kk != "theta"}
                                      for k, v in src_models.items()},
                    "a_k_arm2": {k: float(ak_sqrt[k] ** 2) for k in ks},
                    "a_hat_pool_median": {k: float(np.median(a_by_src[k]))
                                          for k in ks},
                    "a_hat_floor_frac": a_floor_frac},
        "warnings": warnings,
        "per_seed": per_seed,
        "summary": summary,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    path = os.path.join(args.out_dir, f"BRIDGE_JOINT{tag}_{ts}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    log(f"wrote {path}")
    for T in args.Ts:
        print(f"\n=== T = {T} (deployment-weighted; mean over seeds "
              f"{args.seeds}) ===")
        for arm in ARMS:
            v = summary[str(T)]["per_arm"][arm]
            print(f"  {arm:<12} q_ll = {v['q_logloss']['mean']:.4f} "
                  f"[{v['q_logloss']['min']:.4f}, {v['q_logloss']['max']:.4f}]  "
                  f"q_acc = {v['q_acc']['mean']:.4f}  "
                  f"ess = {v['ess_frac']['mean']:.3f}  "
                  f"maxw = {v['max_w_norm']['mean']:.2f}  "
                  f"predvar = {v['pred_deploy_var']['mean']:.3e}")
    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")


if __name__ == "__main__":
    main()
