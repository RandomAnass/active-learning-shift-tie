#!/usr/bin/env python
"""Synthetic Rao-Kupper study of pair selection for nu below and above 3.

Labels drawn from the Rao-Kupper model (Eq. 1) on Gaussian features; selectors: uniform, zero-margin band,
confidence-scaled margin, peak band (Lemma 1) and a greedy D-optimal rule.

Outputs: results/synthetic_rk_<timestamp>.json and the aggregate file.

Usage:
    python synthetic_rk_study.py --n_seeds 30
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

# Make this directory importable when run from anywhere
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))



# =============================================================================
# RAO-KUPPER MODEL (matches paper eq. (1) and Lemma 1)
# =============================================================================


def rk_probs(xi: np.ndarray, nu: float) -> np.ndarray:
    """Compute RK probabilities p_+, p_0, p_- per eq. (1).

    Returns array of shape (n, 3) in column order [p_minus, p_tie, p_plus]
    so it lines up with class indices y in {0, 1, 2} for - / 0 / + .
    """
    # Use log-space to stay stable at large |xi|
    log_nu = np.log(nu)
    # p_+ = e^xi / (nu + e^xi) = 1 / (nu e^{-xi} + 1)
    p_plus = 1.0 / (nu * np.exp(-xi) + 1.0)
    # p_- = 1 / (1 + nu e^xi) = 1 / (1 + e^{xi + log nu})
    p_minus = 1.0 / (1.0 + np.exp(xi + log_nu))
    p_tie = 1.0 - p_plus - p_minus
    # Numerical safety; tie can drift slightly negative due to fp.
    p_tie = np.clip(p_tie, 0.0, 1.0)
    out = np.stack([p_minus, p_tie, p_plus], axis=-1)
    # Renormalize (paranoia; max drift O(1e-16)).
    out = out / out.sum(axis=-1, keepdims=True)
    return out


def lambda_rk(xi: np.ndarray, nu: float) -> np.ndarray:
    """Scalar Fisher information for xi (eq. (9)).

    Stable in xi by clipping the exponent. Lambda decays to 0 exponentially
    as |xi| -> infinity, so clipping at +/- 50 has no effect on the value
    (~e^-50) but prevents fp overflow in the polynomial.
    """
    xi_c = np.clip(np.asarray(xi, dtype=np.float64), -50.0, 50.0)
    e = np.exp(xi_c)
    num = nu * nu * e * (nu * e * e + 2.0 * e + nu)
    den = (nu + e) ** 2 * (1.0 + nu * e) ** 2
    out = num / den
    # Force zero where the unclipped xi was extreme (paranoia)
    return np.where(np.abs(np.asarray(xi)) > 50.0, 0.0, out)


def xi_peak(nu: float) -> float:
    """xi*_nu = log t_nu (eq. (10)). Returns 0 if nu<=3."""
    a = nu - 3.0 / nu
    disc = a * a - 4.0
    if disc <= 0:
        return 0.0
    t = (a + np.sqrt(disc)) / 2.0
    return float(np.log(t))


def sample_rk_labels(xi: np.ndarray, nu: float, rng: np.random.Generator) -> np.ndarray:
    """Sample y in {0, 1, 2} = {-, 0, +} from RK(xi, nu)."""
    P = rk_probs(xi, nu)
    u = rng.random(len(xi))
    c = np.cumsum(P, axis=1)
    # vectorized inverse CDF
    y = (u[:, None] > c).sum(axis=1)  # 0 if u<c[:,0], 1 if u<c[:,1], 2 otherwise
    return y.astype(np.int8)


# =============================================================================
# JOINT MLE in (theta, log nu), with observable c(z)
# =============================================================================


def _rk_nll_and_grad(
    params: np.ndarray, Z: np.ndarray, c: np.ndarray, y: np.ndarray, l2: float
) -> Tuple[float, np.ndarray]:
    """3-class RK negative log likelihood + gradient.

    Parameters
    ----------
    params : (d + 1,)  packed [theta, log_nu].
    Z      : (n, d)    raw features.
    c      : (n,)      observable scale c(z) = 1 / s(z), so xi = c * (Z theta).
    y      : (n,)      labels in {0, 1, 2}.
    l2     : float     L2 penalty on theta only (log_nu unpenalized).

    Returns
    -------
    nll, grad (d+1,)
    """
    d = Z.shape[1]
    theta = params[:d]
    log_nu = params[d]
    nu = np.exp(log_nu)
    log_nu_val = log_nu  # alias

    # xi = c * <Z, theta>, length n
    margin = Z @ theta
    xi = c * margin

    # p_plus, p_minus in log space for stability:
    # log p_+ = -log(1 + nu * e^{-xi}) = -softplus(-xi + log nu)
    # log p_- = -log(1 + e^{xi + log nu}) = -softplus(xi + log nu)
    # We use np.logaddexp for stability.
    log1p_e_neg = np.logaddexp(0.0, -xi + log_nu_val)
    log1p_e_pos = np.logaddexp(0.0, xi + log_nu_val)
    log_p_plus = -log1p_e_neg
    log_p_minus = -log1p_e_pos
    # log(p_+ + p_-)
    log_pplus_or_pminus = np.logaddexp(log_p_plus, log_p_minus)
    # p_tie = 1 - p_+ - p_- ; compute log p_tie = log1p(-exp(log_pplus_or_pminus))
    # use a stable expression
    p_pos_neg = np.exp(log_pplus_or_pminus)
    p_tie = np.clip(1.0 - p_pos_neg, 1e-300, 1.0)
    log_p_tie = np.log(p_tie)

    # Per-sample log-prob
    n = len(y)
    log_p = np.empty(n)
    mask_minus = y == 0
    mask_tie = y == 1
    mask_plus = y == 2
    log_p[mask_minus] = log_p_minus[mask_minus]
    log_p[mask_tie] = log_p_tie[mask_tie]
    log_p[mask_plus] = log_p_plus[mask_plus]

    nll = -np.mean(log_p) + 0.5 * l2 * np.sum(theta * theta)

    # Gradients (per-sample, then averaged).
    # d/dxi log p_+ = nu / (nu + e^xi) = sigmoid(-xi + log_nu)
    # d/dxi log p_- = -nu e^xi / (1 + nu e^xi) = -sigmoid(xi + log_nu)
    # d/dxi log p_0 = nu (1 - e^{2 xi}) / ((nu + e^xi)(1 + nu e^xi))
    #               = (nu/(nu+e^xi)) - (nu e^xi/(1 + nu e^xi))
    #               = sigmoid(-xi + log_nu) - sigmoid(xi + log_nu).
    # d/d(log nu) log p_+ = -nu/(nu + e^xi) = -sigmoid(-xi + log_nu)  [chain via d/dnu * nu]
    # d/d(log nu) log p_- = -nu e^xi/(1 + nu e^xi) = -sigmoid(xi + log_nu)
    # d/d(log nu) log p_0 = 2 nu^2 / (nu^2 - 1)  [from d log(nu^2-1)/d log nu]
    #                       - sigmoid(-xi + log_nu) - sigmoid(xi + log_nu)
    # (the constant 2 nu^2 / (nu^2 - 1) is what we get from
    #   d/d(log nu) log(nu^2 - 1) = 2 nu^2 / (nu^2 - 1) )

    s_neg = 1.0 / (1.0 + np.exp(xi - log_nu_val))  # sigmoid(-xi + log_nu)
    s_pos = 1.0 / (1.0 + np.exp(-xi - log_nu_val))  # sigmoid(xi + log_nu)

    # d/dxi of log p[y]
    dlog_p_dxi = np.zeros(n)
    dlog_p_dxi[mask_plus] = s_neg[mask_plus]
    dlog_p_dxi[mask_minus] = -s_pos[mask_minus]
    dlog_p_dxi[mask_tie] = s_neg[mask_tie] - s_pos[mask_tie]

    # d/d(log_nu) of log p[y]
    dlog_p_dlnu = np.zeros(n)
    dlog_p_dlnu[mask_plus] = -s_neg[mask_plus]
    dlog_p_dlnu[mask_minus] = -s_pos[mask_minus]
    if mask_tie.any():
        # 2 nu^2 / (nu^2 - 1) needs nu > 1; we always have nu>=1.
        # When nu == 1 there are no ties (p_tie=0 a.s.), so mask_tie is empty.
        denom = nu * nu - 1.0
        # guard against nu = 1 numerically (no tie samples will exist, but be safe)
        const = 2.0 * nu * nu / denom if denom > 1e-12 else 0.0
        dlog_p_dlnu[mask_tie] = const - s_neg[mask_tie] - s_pos[mask_tie]

    # Chain to theta: d xi / d theta = c * Z[i]
    # grad_theta nll = - mean( dlog_p_dxi[i] * c[i] * Z[i] ) + l2 * theta
    weights = dlog_p_dxi * c
    grad_theta = -(weights @ Z) / n + l2 * theta

    grad_log_nu = -np.mean(dlog_p_dlnu)

    grad = np.empty(d + 1)
    grad[:d] = grad_theta
    grad[d] = grad_log_nu
    return float(nll), grad


def fit_rk_mle(
    Z: np.ndarray,
    c: np.ndarray,
    y: np.ndarray,
    l2: float = 1e-3,
    theta_init: Optional[np.ndarray] = None,
    log_nu_init: float = 0.7,
    log_nu_bounds: Tuple[float, float] = (0.0, np.log(50.0)),
    maxiter: int = 200,
) -> Tuple[np.ndarray, float]:
    """Fit RK MLE jointly. Returns (theta_hat, nu_hat).

    nu >= 1 is enforced via the bounds on log nu (lower = 0 => nu >= 1).
    Empty class for ties (when nu_init = 1) is fine: gradient is well defined.
    """
    d = Z.shape[1]
    if theta_init is None:
        theta_init = np.zeros(d)
    x0 = np.concatenate([theta_init, [log_nu_init]])
    bounds = [(None, None)] * d + [log_nu_bounds]
    res = minimize(
        lambda p: _rk_nll_and_grad(p, Z, c, y, l2),
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-6},
    )
    theta_hat = res.x[:d]
    nu_hat = float(np.exp(res.x[d]))
    return theta_hat, nu_hat


# =============================================================================
# DATA GENERATION
# =============================================================================


def make_spectrum_for_deff(d: int, d_eff_target: float) -> np.ndarray:
    """Diagonal power-law spectrum sigma_i = 1 / (i+1)^alpha, tuned so that
    d_eff = (sum sigma)^2 / sum(sigma^2) matches d_eff_target.

    Returns spectrum scaled so that mean(sigma) = 1.0 (so ||z||^2 ~ d).
    """
    if d_eff_target >= d:
        spec = np.ones(d)
        return spec

    def deff_for_alpha(alpha: float) -> float:
        idx = np.arange(1, d + 1, dtype=float)
        s = idx ** (-alpha)
        return float(s.sum() ** 2 / (s * s).sum())

    # Bisect on alpha. alpha=0 -> deff=d (max); large alpha -> deff approaches 1.
    lo, hi = 0.0, 4.0
    while deff_for_alpha(hi) > d_eff_target and hi < 64.0:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if deff_for_alpha(mid) > d_eff_target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    idx = np.arange(1, d + 1, dtype=float)
    spec = idx ** (-alpha)
    spec = spec * (d / spec.sum())  # mean = 1
    return spec


def sample_scale(n: int, cv: float, rng: np.random.Generator) -> np.ndarray:
    """Generate per-pair scale s(z) with mean 1 and CV (sd/mean) = cv.

    Use log-normal so s > 0 strictly. cv=0 => constant 1.
    """
    if cv <= 0:
        return np.ones(n)
    # For log-normal, if log s ~ N(mu, sig^2), then mean = exp(mu+sig^2/2),
    # CV = sqrt(exp(sig^2)-1). So sig^2 = log(1+cv^2).
    sig2 = np.log1p(cv * cv)
    sig = float(np.sqrt(sig2))
    mu = -0.5 * sig2  # so that mean = 1
    return np.exp(rng.normal(loc=mu, scale=sig, size=n))


def generate_synthetic_pool(
    n: int,
    d: int,
    d_eff_target: float,
    nu: float,
    cv: float,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    return_diagnostics: bool = False,
) -> Dict:
    """Generate a synthetic pool of pairs with RK labels.

    Returns dict with keys: Z (n, d), s (n,), c (n,), xi (n,), y (n,), and
    optionally spec (d,), Sigma_diag (d,), deff_realized (float).
    """
    spec = make_spectrum_for_deff(d, d_eff_target)
    # z ~ N(0, diag(spec)) directly (Sigma is diagonal in the canonical basis).
    Z = rng.normal(size=(n, d)) * np.sqrt(spec)[None, :]
    s = sample_scale(n, cv, rng)
    c = 1.0 / s  # scale "multiplies" the linear margin in xi
    raw_margin = Z @ theta_star
    xi = c * raw_margin
    y = sample_rk_labels(xi, nu, rng)
    out = dict(Z=Z, s=s, c=c, xi=xi, y=y)
    if return_diagnostics:
        out["spec"] = spec
        out["deff_realized"] = float(spec.sum() ** 2 / (spec * spec).sum())
    return out


# =============================================================================
# SELECTORS
# =============================================================================


def _pilot_fit(
    Z: np.ndarray, c: np.ndarray, y: np.ndarray, n_pilot: int, rng: np.random.Generator,
    l2: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Random pilot fit. Returns (pilot_idx, theta_hat, nu_hat, margin_pilot)."""
    n = len(y)
    n_pilot = min(n_pilot, n)
    pilot_idx = rng.choice(n, n_pilot, replace=False)
    theta_hat, nu_hat = fit_rk_mle(
        Z[pilot_idx], c[pilot_idx], y[pilot_idx], l2=l2
    )
    # xi_hat on full pool for the selector (uses observable c, not s).
    xi_hat = c * (Z @ theta_hat)
    return pilot_idx, theta_hat, nu_hat, xi_hat


def select_passive(
    Z: np.ndarray, c: np.ndarray, s: np.ndarray, y: np.ndarray, T: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    return rng.choice(n, min(T, n), replace=False)


def select_margin_twophase(
    Z: np.ndarray, c: np.ndarray, s: np.ndarray, y: np.ndarray, T: int, seed: int,
    explore_fraction: float = 0.33,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    n_pilot = min(max(int(explore_fraction * T), 200), n)
    pilot_idx, theta_hat, nu_hat, xi_hat = _pilot_fit(Z, c, y, n_pilot, rng)
    remaining_mask = np.ones(n, dtype=bool)
    remaining_mask[pilot_idx] = False
    remaining = np.where(remaining_mask)[0]
    margins = np.abs(xi_hat[remaining])
    n_select = min(T - len(pilot_idx), len(remaining))
    sel = remaining[np.argsort(margins)[:n_select]]
    return np.concatenate([pilot_idx, sel])


def select_margin_confidence(
    Z: np.ndarray, c: np.ndarray, s: np.ndarray, y: np.ndarray, T: int, seed: int,
    explore_fraction: float = 0.33,
    s_eps: float = 1e-3,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    n_pilot = min(max(int(explore_fraction * T), 200), n)
    pilot_idx, theta_hat, nu_hat, xi_hat = _pilot_fit(Z, c, y, n_pilot, rng)
    remaining_mask = np.ones(n, dtype=bool)
    remaining_mask[pilot_idx] = False
    remaining = np.where(remaining_mask)[0]
    s_rem = np.maximum(s[remaining], s_eps)
    acq = np.abs(xi_hat[remaining]) / s_rem
    n_select = min(T - len(pilot_idx), len(remaining))
    sel = remaining[np.argsort(acq)[:n_select]]
    return np.concatenate([pilot_idx, sel])


def select_peak_aware(
    Z: np.ndarray, c: np.ndarray, s: np.ndarray, y: np.ndarray, T: int, seed: int,
    explore_fraction: float = 0.33,
) -> np.ndarray:
    """Slab centered at |xi| = xi*_{nu_hat} (eq. (10)).

    For nu_hat <= 3, xi*_nu = 0 and this reduces exactly to margin_twophase.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    n_pilot = min(max(int(explore_fraction * T), 200), n)
    pilot_idx, theta_hat, nu_hat, xi_hat = _pilot_fit(Z, c, y, n_pilot, rng)
    xs = xi_peak(nu_hat)
    remaining_mask = np.ones(n, dtype=bool)
    remaining_mask[pilot_idx] = False
    remaining = np.where(remaining_mask)[0]
    # | |xi| - xi* | for each candidate
    abs_xi = np.abs(xi_hat[remaining])
    score = np.abs(abs_xi - xs)  # smaller = closer to peak
    n_select = min(T - len(pilot_idx), len(remaining))
    sel = remaining[np.argsort(score)[:n_select]]
    return np.concatenate([pilot_idx, sel])


def select_oracle_fisher(
    Z: np.ndarray, c: np.ndarray, s: np.ndarray, y: np.ndarray, T: int, seed: int,
    explore_fraction: float = 0.33,
    candidate_subsample: int = 5000,
    refit_every: int = 1000,
    rescore_every: int = 50,
) -> np.ndarray:
    """Greedy D-optimal score q_nu(z) * z^T A^{-1} z (Fisher/leverage rule, Appendix C.9).

    The leverage matrix A is maintained via Sherman-Morrison with the RK
    Fisher weight q_nu(z) = c(z)^2 * lambda_nu(c(z) theta_hat^T z).

    Implementation notes for tractability:
    - Candidate pool is a random subsample of size ``candidate_subsample`` for
      O(T) memory + O(|cand| * d) per scoring pass. When the candidate set is
      exhausted (e.g., T > candidate_subsample), we refresh it from the
      remaining unlabeled pool.
    - Scores are recomputed every ``rescore_every`` picks (not after every
      single pick). The rank-1 Sherman-Morrison update to A_inv would let us
      decrement leverage cheaply, but recomputing the chunked leverage on a
      moderately small candidate set every 50 steps is faster in practice.
    """
    rng = np.random.default_rng(seed)
    n, d = Z.shape
    n_pilot = min(max(int(explore_fraction * T), 200), n)
    pilot_idx, theta_hat, nu_hat, xi_hat = _pilot_fit(Z, c, y, n_pilot, rng)

    # Initial A from pilot (Fisher-weighted).
    pilot_xi = xi_hat[pilot_idx]
    pilot_w = (c[pilot_idx] ** 2) * lambda_rk(pilot_xi, nu_hat)
    Zp = Z[pilot_idx]
    A = (Zp.T * pilot_w) @ Zp + 1e-2 * np.eye(d)
    A_inv = np.linalg.inv(A)

    selected_set = set(pilot_idx.tolist())
    selected = list(pilot_idx)
    n_to_select = max(0, T - len(selected))

    def _draw_candidates():
        rem = np.fromiter(
            (i for i in range(n) if i not in selected_set), dtype=np.int64
        )
        if len(rem) > candidate_subsample:
            rem = rng.choice(rem, candidate_subsample, replace=False)
        return rem

    step = 0
    while step < n_to_select:
        # Optional refit using all labeled so far.
        if step > 0 and step % refit_every == 0:
            theta_hat, nu_hat = fit_rk_mle(
                Z[selected], c[selected], y[selected], l2=1e-3,
                theta_init=theta_hat, log_nu_init=float(np.log(nu_hat)),
            )
            xi_hat = c * (Z @ theta_hat)

        cand = _draw_candidates()
        if len(cand) == 0:
            break
        xi_c = xi_hat[cand]
        q = (c[cand] ** 2) * lambda_rk(xi_c, nu_hat)
        Zc = Z[cand]
        Az = Zc @ A_inv
        lev = np.einsum("ij,ij->i", Az, Zc)
        scores = q * lev

        # Batch-pick the top ``rescore_every`` candidates from this scoring
        # pass, then rescore (also re-draws the candidate set, which prevents
        # the same neighborhood from being selected repeatedly without an
        # updated A_inv).
        n_take = min(rescore_every, n_to_select - step, len(cand))
        order = np.argsort(-scores)[:n_take]
        for j in order:
            best_idx = int(cand[j])
            if best_idx in selected_set:
                continue
            selected.append(best_idx)
            selected_set.add(best_idx)
            z = Z[best_idx]
            w = float(q[j])
            if w > 0:
                wz = np.sqrt(w) * z
                Aw = A_inv @ wz
                denom = 1.0 + float(wz @ Aw)
                if denom > 1e-10:
                    A_inv = A_inv - np.outer(Aw, Aw) / denom
            step += 1
            if step >= n_to_select:
                break

    return np.array(selected)


SELECTORS = {
    "passive": select_passive,
    "margin_twophase": select_margin_twophase,
    "margin_confidence": select_margin_confidence,
    "peak_aware": select_peak_aware,
    "oracle_fisher": select_oracle_fisher,
}


# =============================================================================
# EVAL
# =============================================================================


def evaluate(theta_hat: np.ndarray, nu_hat: float, test: Dict) -> Dict[str, float]:
    """Evaluate on a held-out RK test set.

    - pairwise accuracy: on +/- examples only (drop ties), use sign of xi_hat.
    - log_loss: 3-class mean negative log probability under fitted (theta_hat, nu_hat).
    """
    Z, c, y = test["Z"], test["c"], test["y"]
    xi_hat = c * (Z @ theta_hat)
    # Pairwise accuracy (drop ties for the metric)
    mask = (y == 0) | (y == 2)
    # Sign convention: y=2 -> +, y=0 -> -; predict + iff xi_hat > 0
    pred_plus = xi_hat[mask] > 0
    true_plus = y[mask] == 2
    pacc = float((pred_plus == true_plus).mean()) if mask.any() else float("nan")

    P = rk_probs(xi_hat, nu_hat)
    # one-hot picked prob; log
    eps = 1e-300
    p_pick = np.maximum(P[np.arange(len(y)), y], eps)
    ll = float(-np.log(p_pick).mean())

    # tie fraction (sanity)
    tie_frac = float((y == 1).mean())
    return dict(pacc=pacc, log_loss=ll, tie_frac=tie_frac, nu_hat=float(nu_hat))


# =============================================================================
# ONE TRIAL
# =============================================================================


def run_one_trial(args: Dict) -> Dict:
    """One (nu, d, d_eff, cv, T, selector, seed) cell.

    A *cell* shares pool, theta_star and test set across all selectors so
    gap_acc within seed is well defined.

    For efficiency we don't run one trial per selector: we run all selectors
    in one cell. The driver schedules one job per (nu, d, deff, cv, T, seed).
    """
    nu = args["nu"]
    d = args["d"]
    d_eff = args["d_eff"]
    cv = args["cv"]
    T = args["T"]
    seed = args["seed"]
    pool_size = args["pool_size"]
    test_size = args["test_size"]
    selectors = args["selectors"]

    rng = np.random.default_rng(seed)
    # theta_* uniform on unit sphere
    theta_star = rng.normal(size=d)
    theta_star = theta_star / np.linalg.norm(theta_star)

    pool = generate_synthetic_pool(
        pool_size, d, d_eff, nu, cv, theta_star, rng, return_diagnostics=True
    )
    test = generate_synthetic_pool(
        test_size, d, d_eff, nu, cv, theta_star, rng, return_diagnostics=False
    )

    out = {
        "config": {
            "nu": nu, "d": d, "d_eff_target": d_eff,
            "deff_realized": pool["deff_realized"], "cv": cv,
            "T": T, "seed": seed,
            "pool_size": pool_size, "test_size": test_size,
            "xi_peak_true": xi_peak(nu),
        },
        "metrics": {},
    }

    for name in selectors:
        sel_fn = SELECTORS[name]
        t0 = time.time()
        sel = sel_fn(pool["Z"], pool["c"], pool["s"], pool["y"], T=T, seed=seed)
        sel = np.unique(sel)
        # Fit RK MLE on the labeled set.
        theta_hat, nu_hat = fit_rk_mle(
            pool["Z"][sel], pool["c"][sel], pool["y"][sel], l2=1e-3
        )
        elapsed = time.time() - t0
        ev = evaluate(theta_hat, nu_hat, test)
        ev["n_labeled"] = int(len(sel))
        ev["wall_sec"] = elapsed
        out["metrics"][name] = ev

    return out


# =============================================================================
# DRIVER
# =============================================================================


def _set_thread_caps(num_threads: int = 1) -> None:
    for var in (
        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = str(num_threads)


def _worker_init(num_threads: int, cores: List[int], counter, lock) -> None:
    """Per-worker thread cap (BLAS, OMP) + CPU pinning. Runs in each worker.

    We use a shared multiprocessing.Value counter (with a lock) to give each
    worker a unique index modulo len(cores), then pin to cores[idx]. This is
    the standard cross-platform way to assign distinct cores to a pool.
    """
    _set_thread_caps(num_threads)
    if cores:
        try:
            with lock:
                idx = counter.value
                counter.value += 1
            core = cores[idx % len(cores)]
            os.sched_setaffinity(0, {core})
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=str(SCRIPT_DIR / "results"))
    p.add_argument("--fig_dir", default=str(SCRIPT_DIR / "figures"))
    p.add_argument("--n_seeds", type=int, default=30)
    p.add_argument("--n_workers", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="Tiny sweep for verification")
    p.add_argument(
        "--core_first", type=int, default=24,
        help="First CPU core to pin worker to (cores [first, first+n_workers))",
    )
    p.add_argument(
        "--core_last", type=int, default=31,
        help="Last CPU core (inclusive) to pin workers across",
    )
    p.add_argument(
        "--resume_from", default=None,
        help="Path to a partial-jsonl from a prior run; cells already there are skipped",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)

    selectors = ["passive", "margin_twophase", "margin_confidence",
                 "peak_aware", "oracle_fisher"]

    if args.smoke:
        nus = [1, 4]
        ds = [20, 100]
        d_effs = {20: 15, 100: 40}
        cvs = [0.0, 1.0]
        Ts = [500, 2000]
        n_seeds = 3
        pool_size = 30000
        test_size = 5000
    else:
        nus = [1, 2, 3, 4, 6, 10]
        ds = [20, 100, 500]
        # d_eff target chosen as ~0.75 d (moderate decay so spectrum is not pathological)
        d_effs = {20: 15, 100: 60, 500: 200}
        cvs = [0.0, 0.5, 1.0]
        Ts = [500, 1000, 2000, 5000, 10000, 20000]
        n_seeds = int(args.n_seeds)
        # Pool >> max T but bounded for memory at d=500: 50k * 500 * 8B = 200 MB.
        pool_size = 50000
        test_size = 10000

    jobs = []
    for nu, d, cv, T, seed in itertools.product(nus, ds, cvs, Ts, range(n_seeds)):
        # Skip impossibly large T relative to pool.
        if T > pool_size - 2000:
            continue
        jobs.append(dict(
            nu=nu, d=d, d_eff=d_effs[d], cv=cv, T=T, seed=seed,
            pool_size=pool_size, test_size=test_size, selectors=selectors,
        ))

    print(f"[driver] {len(jobs)} cells x {len(selectors)} selectors = "
          f"{len(jobs) * len(selectors)} fits; n_seeds={n_seeds}; workers={args.n_workers}",
          flush=True)
    t_start = time.time()

    # Pin parent to last core to leave workers undisturbed.
    try:
        os.sched_setaffinity(0, {args.core_last})
    except Exception:
        pass

    _set_thread_caps(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = out_dir / f"synthetic_rk_{timestamp}.json"
    partial_path = out_dir / f"synthetic_rk_{timestamp}.partial.jsonl"

    # Resume support: if --resume_from is given, skip cells already completed.
    done_keys = set()
    pre_results = []
    if args.resume_from and os.path.exists(args.resume_from):
        with open(args.resume_from) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    c = obj["config"]
                    k = (c["nu"], c["d"], c["cv"], c["T"], c["seed"])
                    done_keys.add(k)
                    pre_results.append(obj)
                except Exception:
                    continue
        print(f"[driver] resume: loaded {len(done_keys)} done cells from "
              f"{args.resume_from}", flush=True)

    jobs = [j for j in jobs if (j["nu"], j["d"], j["cv"], j["T"], j["seed"]) not in done_keys]
    print(f"[driver] {len(jobs)} new cells to run "
          f"(after skipping {len(done_keys)} resumed)", flush=True)

    results = list(pre_results)
    cores = list(range(args.core_first, args.core_last + 1))
    n_workers = min(args.n_workers, len(cores))
    print(f"[driver] pinning {n_workers} workers across cores "
          f"{cores[:n_workers]}", flush=True)

    import multiprocessing as mp
    mp_ctx = mp.get_context("fork")
    counter = mp_ctx.Value("i", 0)
    lock = mp_ctx.Lock()

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(1, cores[:n_workers], counter, lock),
    ) as ex:
        futures = {ex.submit(run_one_trial, j): j for j in jobs}
        done = 0
        # Append to partial-file (preserve any pre-existing rows).
        partial_mode = "a" if (args.resume_from and Path(args.resume_from).resolve() == partial_path.resolve()) else "w"
        with open(partial_path, partial_mode) as pf:
            # If we resumed but partial_path != resume_from, dump pre-results first.
            if args.resume_from and partial_mode == "w":
                for obj in pre_results:
                    pf.write(json.dumps(obj) + "\n")
                pf.flush()
            for fut in as_completed(futures):
                done += 1
                try:
                    r = fut.result()
                except Exception as e:
                    j = futures[fut]
                    print(f"[driver][error] cell {j}: {e}", flush=True)
                    continue
                results.append(r)
                pf.write(json.dumps(r) + "\n")
                pf.flush()
                if done % 25 == 0 or done == len(jobs):
                    elapsed = time.time() - t_start
                    eta = (elapsed / done) * (len(jobs) - done)
                    print(f"[driver] {done}/{len(jobs)} new cells "
                          f"({done + len(pre_results)}/{len(jobs) + len(pre_results)} total) | "
                          f"elapsed {elapsed/60:.1f} min | "
                          f"ETA {eta/60:.1f} min", flush=True)

    elapsed = time.time() - t_start
    payload = {
        "config": {
            "nus": nus, "ds": ds, "d_effs": d_effs, "cvs": cvs, "Ts": Ts,
            "n_seeds": n_seeds, "selectors": selectors,
            "pool_size": pool_size, "test_size": test_size,
            "elapsed_sec": elapsed,
        },
        "results": results,
    }

    with open(results_path, "w") as f:
        json.dump(payload, f)
    # Drop the partial-jsonl now that the consolidated json is written.
    try:
        os.remove(partial_path)
    except OSError:
        pass
    print(f"[driver] done. Wrote {results_path}  (elapsed {elapsed/60:.1f} min)",
          flush=True)
    print(f"[driver] selectors: {selectors}", flush=True)


if __name__ == "__main__":
    main()
