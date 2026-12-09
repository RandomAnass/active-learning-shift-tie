"""Tie-aware pair selection on master chess games (Q-bert/Elite-Chess-Games).

Fits a Rao-Kupper model with one strength per player, then compares uniform sampling, the zero-margin band
and the band at the information peak (Lemma 1) in a two-phase active-learning loop.

Usage:
    python chess_analysis_subset.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import ttest_rel

SCRIPT_DIR = Path(__file__).resolve().parent

REPO_ID = "Q-bert/Elite-Chess-Games"
PARQUET_REL = "data/train-00000-of-00001.parquet"


# =============================================================================
# RAO--KUPPER MODEL (asymmetric form, Definition eq. (1))
# =============================================================================


def rk_probs(xi: np.ndarray, nu: float) -> np.ndarray:
    """Return (n, 3) array with columns [p_a_wins, p_b_wins, p_draw].

    Asymmetric form (paper Definition eq. (1)):
      p_a = e^xi / (nu + e^xi)
      p_b = 1 / (1 + nu * e^xi)
      p_t = (nu^2 - 1) e^xi / ((nu + e^xi)(1 + nu e^xi)) = 1 - p_a - p_b
    Computed in log-space via logaddexp for stability at |xi| large.
    """
    xi = np.asarray(xi, dtype=np.float64)
    log_nu = float(np.log(nu))
    # log p_a = xi - log(nu + e^xi) = xi - logaddexp(log nu, xi)
    log_p_a = xi - np.logaddexp(log_nu, xi)
    # log p_b = -log(1 + nu * e^xi) = -logaddexp(0, xi + log nu)
    log_p_b = -np.logaddexp(0.0, xi + log_nu)
    p_a = np.exp(log_p_a)
    p_b = np.exp(log_p_b)
    p_t = np.clip(1.0 - p_a - p_b, 0.0, 1.0)
    out = np.stack([p_a, p_b, p_t], axis=-1)
    out = out / out.sum(axis=-1, keepdims=True)  # fp paranoia
    return out


def lambda_rk_closed(xi: float, nu: float) -> float:
    """Scalar Fisher information for xi under asymmetric RK (eq. (9)).

    Derived from p_a, p_b, p_t scores; equivalent to the explicit formula
    in the synthetic_rk_study.py module (which uses a transposed sign
    convention; we use the chess-natural one where xi>0 means white better).
    """
    xi = float(xi)
    e_xi = np.exp(np.clip(xi, -50.0, 50.0))
    # Scores:
    # d log p_a / d xi = 1 - e^xi/(nu+e^xi) = nu/(nu+e^xi)
    # d log p_b / d xi = -nu e^xi/(1+nu e^xi)
    # d log p_t / d xi = (1 - e^{2xi})/(nu+e^xi)/(1+nu e^xi) * nu = ...
    # Use numerical scores from rk_probs.
    P = rk_probs(np.array([xi]), nu)[0]
    p_a, p_b, p_t = P[0], P[1], P[2]
    s_a = nu / (nu + e_xi)  # = 1 - p_a
    s_b = -nu * e_xi / (1.0 + nu * e_xi)  # = -(1 - p_b)
    s_t = s_a + s_b  # since p_a + p_t = e^xi/(nu+e^xi) + ... in fact:
    # log p_t = log(nu^2-1) + xi - log(nu+e^xi) - log(1+nu e^xi)
    # d/d xi = 1 - e^xi/(nu+e^xi) - nu e^xi/(1+nu e^xi) = s_a + s_b   ✓
    fisher = (s_a * s_a) * p_a + (s_b * s_b) * p_b + (s_t * s_t) * p_t
    return float(fisher)


def xi_peak(nu: float) -> float:
    """Closed-form Fisher peak xi_nu* (eq. (10)).

    For nu <= 3 the peak is at 0; the function returns 0 in that case
    (the correct Lemma-1 behaviour).  For nu > 3:
      t_nu = (nu - 3/nu + sqrt((nu - 3/nu)^2 - 4)) / 2
      xi_nu* = log t_nu.
    """
    if nu <= 3.0 + 1e-9:
        return 0.0
    a = nu - 3.0 / nu
    disc = a * a - 4.0
    if disc <= 0:
        return 0.0
    t = (a + np.sqrt(disc)) / 2.0
    return float(np.log(t))


def _rk_nll_and_grad_free(
    params: np.ndarray,
    Z_idx_a: np.ndarray,
    Z_idx_b: np.ndarray,
    y: np.ndarray,
    n_players: int,
    l2_theta: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """RK 3-class NLL + gradient (asymmetric form), with anchor theta[0] = 0.

    Parameters
    ----------
    params : (n_players,) packed [theta_free, log_nu] where
        theta_free = theta[1:] is of length n_players - 1.
    Z_idx_a : (n_games,) int indices of player A (white).
    Z_idx_b : (n_games,) int indices of player B (black).
    y       : (n_games,) labels in {0=a_wins, 1=b_wins, 2=draw}.
    n_players : total number of players (theta dimension).
    l2_theta  : L2 ridge on theta_free (not on log_nu).

    Likelihood:
      log p_a = xi - logaddexp(log nu, xi)
      log p_b = -logaddexp(0, xi + log nu)
      log p_t = log(nu^2 - 1) + xi - logaddexp(log nu, xi) - logaddexp(0, xi+log nu)
              = log(nu^2 - 1) + log p_a + log(p_b * (1 + nu e^xi)) ... or just
              log(nu^2 - 1) + xi - log(nu + e^xi) - log(1 + nu e^xi)
    """
    n_free = n_players - 1
    theta_free = params[:n_free]
    log_nu = params[n_free]
    nu = np.exp(log_nu)

    theta = np.empty(n_players)
    theta[0] = 0.0
    theta[1:] = theta_free

    xi = theta[Z_idx_a] - theta[Z_idx_b]

    # Stable log-prob components
    # alpha = logaddexp(log nu, xi) = log(nu + e^xi)
    # beta  = logaddexp(0, xi + log nu) = log(1 + nu e^xi)
    alpha = np.logaddexp(log_nu, xi)
    beta = np.logaddexp(0.0, xi + log_nu)
    log_p_a = xi - alpha
    log_p_b = -beta
    log_p_t_const = np.log(max(nu * nu - 1.0, 1e-300))  # need nu>1 for tie>0
    log_p_t = log_p_t_const + xi - alpha - beta

    n = len(y)
    log_p = np.empty(n)
    mask_a = (y == 0)
    mask_b = (y == 1)
    mask_t = (y == 2)
    log_p[mask_a] = log_p_a[mask_a]
    log_p[mask_b] = log_p_b[mask_b]
    log_p[mask_t] = log_p_t[mask_t]

    nll = -np.mean(log_p) + 0.5 * l2_theta * np.sum(theta_free * theta_free)

    # Sigmoid quantities
    # sigmoid(xi - log nu) = e^xi/(nu + e^xi) = 1 - nu/(nu+e^xi)
    # sigmoid(xi + log nu) = nu e^xi/(1 + nu e^xi)
    sig_alpha = 1.0 / (1.0 + np.exp(log_nu - xi))   # = e^xi/(nu+e^xi)
    sig_beta = 1.0 / (1.0 + np.exp(-(xi + log_nu)))  # = nu e^xi/(1+nu e^xi)

    # d/dxi log p_a = 1 - sig_alpha
    # d/dxi log p_b = -sig_beta
    # d/dxi log p_t = 1 - sig_alpha - sig_beta
    dlogp_dxi = np.where(mask_a, 1.0 - sig_alpha,
                         np.where(mask_b, -sig_beta,
                                  1.0 - sig_alpha - sig_beta))

    # d/d log_nu (alpha) = nu d/dnu log(nu + e^xi) = nu / (nu + e^xi) = 1 - sig_alpha
    # d/d log_nu (beta)  = nu d/dnu log(1 + nu e^xi) = nu e^xi/(1+nu e^xi) = sig_beta
    # d/d log_nu log p_a = -(1 - sig_alpha)
    # d/d log_nu log p_b = -sig_beta
    # d/d log_nu log p_t = nu d/dnu log(nu^2 - 1) - (1 - sig_alpha) - sig_beta
    #                    = 2 nu^2 / (nu^2 - 1) - (1 - sig_alpha) - sig_beta
    nu2m1 = nu * nu - 1.0
    const_tie = 2.0 * nu * nu / max(nu2m1, 1e-300)
    dlogp_dlnu = np.where(mask_a, -(1.0 - sig_alpha),
                          np.where(mask_b, -sig_beta,
                                   const_tie - (1.0 - sig_alpha) - sig_beta))

    # Accumulate per-player grad of nll
    grad_theta_full = np.zeros(n_players)
    np.add.at(grad_theta_full, Z_idx_a, dlogp_dxi)
    np.add.at(grad_theta_full, Z_idx_b, -dlogp_dxi)
    grad_theta_full = -grad_theta_full / n
    grad_theta_free = grad_theta_full[1:] + l2_theta * theta_free

    grad_log_nu = -np.mean(dlogp_dlnu)

    grad = np.empty(n_players)
    grad[:n_free] = grad_theta_free
    grad[n_free] = grad_log_nu

    return float(nll), grad


def fit_rk_mle(
    Z_idx_a: np.ndarray,
    Z_idx_b: np.ndarray,
    y: np.ndarray,
    n_players: int,
    theta_init: Optional[np.ndarray] = None,
    log_nu_init: float = 1.0,
    log_nu_bounds: Tuple[float, float] = (np.log(1.001), np.log(50.0)),
    l2_theta: float = 1e-3,
    maxiter: int = 500,
    return_status: bool = False,
) -> Tuple[np.ndarray, float, Optional[dict]]:
    """Fit RK MLE jointly on (theta, log_nu) by L-BFGS-B.

    Anchor theta[0] = 0; the returned theta has shape (n_players,).
    """
    n_free = n_players - 1
    if theta_init is None:
        x0 = np.zeros(n_free + 1)
        x0[n_free] = log_nu_init
    else:
        x0 = np.empty(n_free + 1)
        x0[:n_free] = theta_init[1:]
        x0[n_free] = log_nu_init
    bounds = [(None, None)] * n_free + [log_nu_bounds]
    res = minimize(
        lambda p: _rk_nll_and_grad_free(p, Z_idx_a, Z_idx_b, y, n_players, l2_theta),
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-6},
    )
    theta_hat = np.empty(n_players)
    theta_hat[0] = 0.0
    theta_hat[1:] = res.x[:n_free]
    nu_hat = float(np.exp(res.x[n_free]))
    status = dict(
        success=bool(res.success),
        message=str(res.message),
        nit=int(res.nit),
        fun=float(res.fun),
    ) if return_status else None
    return theta_hat, nu_hat, status


# =============================================================================
# SANITY CHECK: closed-form nu_hat = (1 + p_tie@0)/(1 - p_tie@0)
# =============================================================================


def sanity_check_rk_mle(rng_seed: int = 0) -> Dict:
    """Generate a small synthetic chess-like dataset with known nu_true, fit
    the joint MLE, and verify that the closed-form nu_hat from the
    P(tie | xi=0) identity matches within Monte-Carlo noise.
    """
    rng = np.random.default_rng(rng_seed)
    nu_true = 3.2
    n_players = 50
    n_games = 20000
    theta_true = rng.normal(scale=0.6, size=n_players)
    theta_true[0] = 0.0
    a_idx = rng.integers(0, n_players, size=n_games)
    b_idx = rng.integers(0, n_players, size=n_games)
    same = (a_idx == b_idx)
    while same.any():
        b_idx[same] = rng.integers(0, n_players, size=same.sum())
        same = (a_idx == b_idx)
    xi_true = theta_true[a_idx] - theta_true[b_idx]
    P = rk_probs(xi_true, nu_true)
    u = rng.random(n_games)
    c = np.cumsum(P, axis=1)
    y = (u[:, None] > c).sum(axis=1).astype(np.int64)
    theta_hat, nu_hat, _ = fit_rk_mle(a_idx, b_idx, y, n_players, l2_theta=1e-4)
    xi_hat = theta_hat[a_idx] - theta_hat[b_idx]
    near0 = np.abs(xi_hat) < 0.05
    if near0.sum() < 50:
        near0 = np.abs(xi_hat) < 0.1
    p_tie_at_zero = float((y[near0] == 2).mean())
    nu_closed = (1.0 + p_tie_at_zero) / (1.0 - p_tie_at_zero) if p_tie_at_zero < 1.0 else float("inf")
    corr = float(np.corrcoef(theta_true[1:], theta_hat[1:])[0, 1])
    out = dict(
        nu_true=nu_true,
        nu_hat_mle=nu_hat,
        nu_hat_closed=nu_closed,
        p_tie_at_zero=p_tie_at_zero,
        theta_corr=corr,
        n_near_zero=int(near0.sum()),
    )
    return out


# =============================================================================
# DATA LOADING + FILTERING
# =============================================================================


def load_chess_data() -> "pd.DataFrame":
    """Load and clean the Q-bert/Elite-Chess-Games parquet."""
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=PARQUET_REL,
        repo_type="dataset",
        cache_dir=os.environ["HF_DATASETS_CACHE"],
    )
    cols = ["white_player", "black_player", "result"]
    df = pq.read_table(local_path, columns=cols).to_pandas()
    df = df.dropna(subset=["white_player", "black_player"]).copy()
    df = df[df["result"].isin(["1-0", "0-1", "1/2-1/2", "½-½"])].copy()
    df.loc[df["result"] == "½-½", "result"] = "1/2-1/2"
    df = df[df["white_player"] != df["black_player"]].copy()
    df = df.reset_index(drop=True)
    return df


def filter_topN_kmin(
    df: "pd.DataFrame", n_players_top: int, k_min: int
) -> Tuple["pd.DataFrame", List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Filter games to top-N players by total appearances, then iteratively
    drop players with fewer than k_min games against the kept subset.
    """
    import pandas as pd
    counts = pd.concat([df["white_player"], df["black_player"]]).value_counts()
    top_players = set(counts.head(n_players_top).index.tolist())
    mask = df["white_player"].isin(top_players) & df["black_player"].isin(top_players)
    df_sub = df[mask].copy()

    while True:
        sub_counts = pd.concat([df_sub["white_player"], df_sub["black_player"]]).value_counts()
        bad = set(sub_counts[sub_counts < k_min].index.tolist())
        if not bad:
            break
        df_sub = df_sub[~df_sub["white_player"].isin(bad) & ~df_sub["black_player"].isin(bad)].copy()
        if len(df_sub) == 0:
            break

    if len(df_sub) == 0:
        return df_sub, [], np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    players = sorted(set(df_sub["white_player"]).union(df_sub["black_player"]))
    name_to_idx = {p: i for i, p in enumerate(players)}
    a_idx = df_sub["white_player"].map(name_to_idx).values.astype(np.int64)
    b_idx = df_sub["black_player"].map(name_to_idx).values.astype(np.int64)
    res = df_sub["result"].values
    y = np.where(res == "1-0", 0, np.where(res == "0-1", 1, 2)).astype(np.int64)
    df_sub = df_sub.reset_index(drop=True)
    return df_sub, players, a_idx, b_idx, y


# =============================================================================
# SELECTORS
# =============================================================================


def select_passive(
    train_idx: np.ndarray, T: int, seed: int, pilot_idx: np.ndarray,
    theta_pilot: np.ndarray, nu_pilot: float, a_idx_train: np.ndarray,
    b_idx_train: np.ndarray, n_players: int,
) -> np.ndarray:
    """Pick remaining T - |pilot| games uniformly at random from
    the train pool excluding pilot_idx.
    """
    rng = np.random.default_rng(1000 + seed)
    in_pilot = np.zeros(len(train_idx), dtype=bool)
    in_pilot[pilot_idx] = True
    remaining = np.where(~in_pilot)[0]
    n_select = min(T - len(pilot_idx), len(remaining))
    if n_select <= 0:
        return pilot_idx
    sel = rng.choice(remaining, n_select, replace=False)
    return np.concatenate([pilot_idx, sel])


def select_margin_twophase(
    train_idx: np.ndarray, T: int, seed: int, pilot_idx: np.ndarray,
    theta_pilot: np.ndarray, nu_pilot: float, a_idx_train: np.ndarray,
    b_idx_train: np.ndarray, n_players: int,
) -> np.ndarray:
    """Zero-margin slab: from the remaining pool, take the games with the
    smallest |theta_pilot^T z| = |theta_pilot[a] - theta_pilot[b]|.
    """
    in_pilot = np.zeros(len(train_idx), dtype=bool)
    in_pilot[pilot_idx] = True
    remaining = np.where(~in_pilot)[0]
    xi_pilot = theta_pilot[a_idx_train[remaining]] - theta_pilot[b_idx_train[remaining]]
    abs_xi = np.abs(xi_pilot)
    n_select = min(T - len(pilot_idx), len(remaining))
    if n_select <= 0:
        return pilot_idx
    order = np.argsort(abs_xi, kind="stable")[:n_select]
    sel = remaining[order]
    return np.concatenate([pilot_idx, sel])


def select_peak_aware(
    train_idx: np.ndarray, T: int, seed: int, pilot_idx: np.ndarray,
    theta_pilot: np.ndarray, nu_pilot: float, a_idx_train: np.ndarray,
    b_idx_train: np.ndarray, n_players: int,
) -> np.ndarray:
    """Peak-aware slab: take games with |xi_pilot| closest to xi*_nu_pilot.
    For nu_pilot <= 3 this reduces bit-for-bit to margin_twophase.
    """
    in_pilot = np.zeros(len(train_idx), dtype=bool)
    in_pilot[pilot_idx] = True
    remaining = np.where(~in_pilot)[0]
    xs = xi_peak(nu_pilot)
    xi_pilot = theta_pilot[a_idx_train[remaining]] - theta_pilot[b_idx_train[remaining]]
    abs_xi = np.abs(xi_pilot)
    score = np.abs(abs_xi - xs)
    n_select = min(T - len(pilot_idx), len(remaining))
    if n_select <= 0:
        return pilot_idx
    order = np.argsort(score, kind="stable")[:n_select]
    sel = remaining[order]
    return np.concatenate([pilot_idx, sel])


SELECTORS = {
    "passive": select_passive,
    "margin_twophase": select_margin_twophase,
    "peak_aware": select_peak_aware,
}


# =============================================================================
# EVALUATION
# =============================================================================


def evaluate(
    theta_hat: np.ndarray, nu_hat: float,
    a_idx_test: np.ndarray, b_idx_test: np.ndarray, y_test: np.ndarray,
) -> Dict[str, float]:
    """Test-set metrics.

    - outcome_acc: 3-class argmax accuracy (predict most likely of {a, b, t})
    - log_loss:   3-class mean negative log probability
    - tie_acc:    binary accuracy on draw-vs-not-draw using arg-max
    - decisive_pacc: pairwise accuracy on decisive games only (drop ties)
    """
    xi = theta_hat[a_idx_test] - theta_hat[b_idx_test]
    P = rk_probs(xi, nu_hat)
    pred = np.argmax(P, axis=1)
    outcome_acc = float((pred == y_test).mean())
    eps = 1e-300
    p_pick = np.maximum(P[np.arange(len(y_test)), y_test], eps)
    log_loss = float(-np.log(p_pick).mean())
    true_tie = (y_test == 2)
    pred_tie = (pred == 2)
    tie_acc = float((pred_tie == true_tie).mean())
    mask_dec = ~true_tie
    if mask_dec.any():
        pred_dec = (P[mask_dec, 0] > P[mask_dec, 1]).astype(np.int64)
        true_dec = y_test[mask_dec]
        decisive_pacc = float((pred_dec == true_dec).mean())
    else:
        decisive_pacc = float("nan")
    p_draw_at_zero = (nu_hat - 1.0) / (nu_hat + 1.0)
    return dict(
        outcome_acc=outcome_acc,
        log_loss=log_loss,
        tie_acc=tie_acc,
        decisive_pacc=decisive_pacc,
        nu_final=float(nu_hat),
        p_draw_at_zero=float(p_draw_at_zero),
    )


# =============================================================================
# ONE CONFIGURATION (T, seed, all selectors)
# =============================================================================


def stratified_train_test_split(
    a_idx: np.ndarray, b_idx: np.ndarray, n_players: int,
    test_frac: float, rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """80/20 split at the game level, stratified by sum-of-player-frequencies.

    Bins games into 5 quantiles of (count[a] + count[b]) and 80/20-splits
    each bin so the test set tracks the play-frequency distribution.
    """
    n_games = len(a_idx)
    play_counts = np.bincount(np.concatenate([a_idx, b_idx]), minlength=n_players)
    game_freq = play_counts[a_idx] + play_counts[b_idx]
    n_bins = 5
    q_edges = np.quantile(game_freq, np.linspace(0, 1, n_bins + 1))
    q_edges[0] -= 1
    q_edges[-1] += 1
    bin_idx = np.digitize(game_freq, q_edges[1:-1])
    train_list, test_list = [], []
    for b in range(n_bins):
        ids = np.where(bin_idx == b)[0]
        if len(ids) == 0:
            continue
        rng.shuffle(ids)
        n_test = max(1, int(round(test_frac * len(ids))))
        test_list.append(ids[:n_test])
        train_list.append(ids[n_test:])
    train_idx = np.concatenate(train_list)
    test_idx = np.concatenate(test_list)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def run_config(
    a_idx: np.ndarray, b_idx: np.ndarray, y: np.ndarray, n_players: int,
    T: int, seed: int, alpha_pilot: float = 1.0 / 3.0,
    test_frac: float = 0.20,
    selectors_to_run: Optional[List[str]] = None,
) -> Dict:
    """Run all selectors at one (T, seed). Returns dict keyed by selector."""
    if selectors_to_run is None:
        selectors_to_run = list(SELECTORS.keys())
    rng_split = np.random.default_rng(20000 + seed)
    train_idx, test_idx = stratified_train_test_split(
        a_idx, b_idx, n_players, test_frac, rng_split
    )
    a_train = a_idx[train_idx]
    b_train = b_idx[train_idx]
    y_train = y[train_idx]
    a_test = a_idx[test_idx]
    b_test = b_idx[test_idx]
    y_test = y[test_idx]

    n_train = len(train_idx)
    T_eff = min(T, n_train)

    rng_pilot = np.random.default_rng(30000 + seed)
    n_pilot = max(200, int(round(alpha_pilot * T_eff)))
    n_pilot = min(n_pilot, n_train)
    pilot_idx = rng_pilot.choice(n_train, n_pilot, replace=False)
    pilot_idx_sorted = np.sort(pilot_idx)
    a_pilot = a_train[pilot_idx_sorted]
    b_pilot = b_train[pilot_idx_sorted]
    y_pilot = y_train[pilot_idx_sorted]
    theta_pilot, nu_pilot, status_pilot = fit_rk_mle(
        a_pilot, b_pilot, y_pilot, n_players, l2_theta=1e-3, return_status=True,
    )
    pilot_xs = xi_peak(nu_pilot)

    out = dict(
        T=T, seed=seed, T_effective=T_eff, n_train=n_train, n_test=len(test_idx),
        n_pilot=int(n_pilot),
        pilot=dict(nu_hat=float(nu_pilot), xi_peak=float(pilot_xs),
                   theta_sd=float(np.std(theta_pilot[1:])),
                   converged=bool(status_pilot["success"]) if status_pilot else None),
        per_selector={},
    )

    for name in selectors_to_run:
        sel_fn = SELECTORS[name]
        t0 = time.time()
        sel = sel_fn(
            train_idx, T_eff, seed, pilot_idx_sorted,
            theta_pilot, nu_pilot, a_train, b_train, n_players,
        )
        sel = np.unique(sel)
        a_sel = a_train[sel]
        b_sel = b_train[sel]
        y_sel = y_train[sel]
        theta_hat, nu_hat, status_final = fit_rk_mle(
            a_sel, b_sel, y_sel, n_players,
            theta_init=theta_pilot, log_nu_init=float(np.log(nu_pilot)),
            l2_theta=1e-3, return_status=True,
        )
        metrics = evaluate(theta_hat, nu_hat, a_test, b_test, y_test)
        metrics["n_labeled"] = int(len(sel))
        metrics["wall_sec"] = float(time.time() - t0)
        metrics["converged"] = bool(status_final["success"]) if status_final else None
        metrics["theta_sd"] = float(np.std(theta_hat[1:]))
        out["per_selector"][name] = metrics
    return out


# =============================================================================
# AGGREGATION (paired-t between selector pairs, by T)
# =============================================================================


def aggregate_paired(per_T_seed_results: List[Dict]) -> Dict:
    """Compute per-T paired gaps and t-tests between selector pairs."""
    by_T = defaultdict(lambda: defaultdict(list))
    for r in per_T_seed_results:
        T = r["T"]
        for sel, m in r["per_selector"].items():
            by_T[T][sel].append(dict(seed=r["seed"], **m))

    selectors = sorted({s for d in by_T.values() for s in d})
    pairs = [
        ("peak_aware", "margin_twophase"),
        ("peak_aware", "passive"),
        ("margin_twophase", "passive"),
    ]
    metric_keys = ["outcome_acc", "log_loss", "tie_acc", "decisive_pacc"]

    paired_results = {}
    per_T_summary = {}
    for T, sel_dict in by_T.items():
        seeds = sorted(set().union(*(set(d["seed"] for d in lst) for lst in sel_dict.values())))
        index = {(sel, d["seed"]): d for sel, lst in sel_dict.items() for d in lst}
        per_seed = {sel: [index[(sel, s)] for s in seeds if (sel, s) in index] for sel in sel_dict}
        per_T_summary[T] = {}
        for sel, dicts in per_seed.items():
            for mk in metric_keys + ["nu_final"]:
                vals = np.array([d[mk] for d in dicts])
                per_T_summary[T].setdefault(sel, {})[f"{mk}_mean"] = float(np.mean(vals))
                per_T_summary[T][sel][f"{mk}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                per_T_summary[T][sel][f"{mk}_n"] = int(len(vals))
        for sa, sb in pairs:
            if sa not in per_seed or sb not in per_seed:
                continue
            la = per_seed[sa]
            lb = per_seed[sb]
            if len(la) != len(lb) or len(la) < 2:
                continue
            gap = {}
            for mk in metric_keys:
                ax = np.array([d[mk] for d in la])
                bx = np.array([d[mk] for d in lb])
                d = ax - bx
                mean = float(np.mean(d))
                se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
                ci_lo = mean - 1.96 * se
                ci_hi = mean + 1.96 * se
                if np.std(d) > 1e-12:
                    t, p = ttest_rel(ax, bx)
                    pval = float(p)
                    tval = float(t)
                else:
                    pval = float("nan")
                    tval = float("nan")
                gap[mk] = dict(
                    gap_mean=mean, gap_se=se, ci95=(ci_lo, ci_hi),
                    p_value=pval, t_stat=tval, n=int(len(d)),
                    a_mean=float(np.mean(ax)), b_mean=float(np.mean(bx)),
                )
            paired_results.setdefault(T, {})[f"{sa}_vs_{sb}"] = gap

    return dict(paired=paired_results, per_T_summary=per_T_summary, selectors=selectors)


def run_one_setting(
    df, n_players_top: int, k_min: int,
    Ts: List[int], seeds: List[int],
    alpha_pilot: float = 1.0 / 3.0, test_frac: float = 0.20,
    label: str = "main",
    verbose: bool = True,
) -> Dict:
    """Filter, fit Step-1 joint MLE, run Step-2/3 sweep."""
    t0 = time.time()
    df_f, players, a_idx, b_idx, y = filter_topN_kmin(df, n_players_top, k_min)
    if len(df_f) == 0:
        return dict(
            label=label, filter=dict(n_players_top=n_players_top, k_min=k_min,
                                     n_players=0, n_games=0, valid=False),
        )
    n_players = len(players)
    n_games = len(df_f)
    p_draw_marg = float((y == 2).mean())
    p_a_marg = float((y == 0).mean())
    p_b_marg = float((y == 1).mean())
    if verbose:
        print(f"[{label}] Filtered: n_players={n_players}, n_games={n_games}, "
              f"P(draw)={p_draw_marg:.4f}, P(white)={p_a_marg:.4f}, P(black)={p_b_marg:.4f}")

    if verbose:
        print(f"[{label}] Step 1: joint RK MLE on full filtered data...")
    theta_full, nu_full, status_full = fit_rk_mle(
        a_idx, b_idx, y, n_players, l2_theta=1e-4, return_status=True,
    )
    theta_sd = float(np.std(theta_full[1:]))
    theta_min = float(theta_full[1:].min())
    theta_max = float(theta_full[1:].max())
    xi_pk = xi_peak(nu_full)
    p_draw_zero_full = (nu_full - 1.0) / (nu_full + 1.0)
    if verbose:
        print(f"[{label}] Step 1 result: nu_hat={nu_full:.4f}, theta_sd={theta_sd:.3f}, "
              f"theta_min={theta_min:.3f}, theta_max={theta_max:.3f}, "
              f"P(draw|0)={p_draw_zero_full:.4f}, xi_peak={xi_pk:.4f}, "
              f"converged={status_full['success']}, nit={status_full['nit']}")

    step1 = dict(
        n_players=n_players, n_games=n_games,
        p_a_marginal=p_a_marg, p_b_marginal=p_b_marg, p_draw_marginal=p_draw_marg,
        nu_hat_joint=float(nu_full),
        p_draw_at_zero=float(p_draw_zero_full),
        xi_peak_joint=float(xi_pk),
        theta_sd=theta_sd, theta_min=theta_min, theta_max=theta_max,
        converged=bool(status_full["success"]),
        nll_final=float(status_full["fun"]),
        nit=int(status_full["nit"]),
    )

    step2 = []
    if verbose:
        print(f"[{label}] Step 2: two-phase active learning sweep "
              f"T in {Ts}, seeds in {seeds}...")
    for T in Ts:
        for s in seeds:
            t1 = time.time()
            res = run_config(
                a_idx, b_idx, y, n_players, T, s,
                alpha_pilot=alpha_pilot, test_frac=test_frac,
            )
            step2.append(res)
            if verbose:
                row = " ; ".join(
                    f"{name}: outcome_acc={m['outcome_acc']:.4f}"
                    for name, m in res["per_selector"].items()
                )
                print(f"[{label}] T={T} seed={s} ({time.time()-t1:.1f}s) | "
                      f"nu_pilot={res['pilot']['nu_hat']:.3f}, "
                      f"xi*={res['pilot']['xi_peak']:.3f} | {row}")

    step3 = aggregate_paired(step2)

    block = dict(
        label=label,
        filter=dict(n_players_top=n_players_top, k_min=k_min,
                    n_players=n_players, n_games=n_games,
                    p_a_marginal=p_a_marg, p_b_marginal=p_b_marg,
                    p_draw_marginal=p_draw_marg, valid=True),
        step1=step1,
        step2=step2,
        step3=step3,
        elapsed_sec=float(time.time() - t0),
    )
    return block


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=str(SCRIPT_DIR / "results"))
    p.add_argument("--Ts", nargs="+", type=int,
                   default=[2000, 5000, 10000, 20000])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--n_players_main", type=int, default=200)
    p.add_argument("--k_min_main", type=int, default=30)
    p.add_argument("--robust_kmins", nargs="+", type=int, default=[20, 30, 50])
    p.add_argument("--robust_nplayers", nargs="+", type=int, default=[100, 200, 500])
    p.add_argument("--robust_T", type=int, default=10000,
                   help="Single T value used in the robustness sweep")
    p.add_argument("--skip_robustness", action="store_true",
                   help="Skip Step-4 robustness checks (faster smoke run)")
    p.add_argument("--smoke", action="store_true",
                   help="Tiny sweep: Ts=[2000,5000], seeds=[0,1], no robustness")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"peak_aware_chess_{timestamp}.json"

    if args.smoke:
        args.Ts = [2000, 5000]
        args.seeds = [0, 1]
        args.skip_robustness = True

    print(f"=== Peak-aware chess experiment (timestamp={timestamp}) ===")
    print(f"Output: {out_path}")
    print(f"Args: Ts={args.Ts} seeds={args.seeds} "
          f"N={args.n_players_main} K_min={args.k_min_main} "
          f"skip_robustness={args.skip_robustness}")

    print("\n--- Sanity check: closed-form vs joint RK MLE on synthetic ---")
    sanity = sanity_check_rk_mle(rng_seed=0)
    print(f"  nu_true={sanity['nu_true']:.3f}  nu_hat_mle={sanity['nu_hat_mle']:.3f}  "
          f"nu_hat_closed={sanity['nu_hat_closed']:.3f}")
    print(f"  P(tie|xi~0)={sanity['p_tie_at_zero']:.4f} on {sanity['n_near_zero']} samples")
    print(f"  theta corr (true vs hat) = {sanity['theta_corr']:.4f}")
    sanity["passed"] = bool(
        abs(sanity["nu_hat_mle"] - sanity["nu_true"]) < 0.2 and
        sanity["theta_corr"] > 0.95
    )
    print(f"  -> {'PASS' if sanity['passed'] else 'FAIL'}")

    print("\n--- Loading chess data ---")
    df = load_chess_data()
    print(f"  raw n_games={len(df)}")

    full_results = dict(
        timestamp=timestamp,
        args=vars(args),
        sanity_check=sanity,
        main=None,
        robustness=[],
    )

    print(f"\n=== MAIN setting: N={args.n_players_main}, K_min={args.k_min_main} ===")
    main_block = run_one_setting(
        df, args.n_players_main, args.k_min_main,
        args.Ts, args.seeds, label="main",
    )
    full_results["main"] = main_block

    with open(out_path, "w") as f:
        json.dump(full_results, f, indent=2)

    if not args.skip_robustness:
        print(f"\n=== ROBUSTNESS A: vary K_min at N={args.n_players_main}, T={args.robust_T} ===")
        for k_min in args.robust_kmins:
            if k_min == args.k_min_main:
                continue
            block = run_one_setting(
                df, args.n_players_main, k_min,
                [args.robust_T], args.seeds,
                label=f"robust_kmin_{k_min}",
            )
            full_results["robustness"].append(block)
            with open(out_path, "w") as f:
                json.dump(full_results, f, indent=2)

        print(f"\n=== ROBUSTNESS B: vary N_players at K_min={args.k_min_main}, T={args.robust_T} ===")
        for n_top in args.robust_nplayers:
            if n_top == args.n_players_main:
                continue
            block = run_one_setting(
                df, n_top, args.k_min_main,
                [args.robust_T], args.seeds,
                label=f"robust_nplayers_{n_top}",
            )
            full_results["robustness"].append(block)
            with open(out_path, "w") as f:
                json.dump(full_results, f, indent=2)

    with open(out_path, "w") as f:
        json.dump(full_results, f, indent=2)

    print("\n=== HEADLINE: peak_aware vs margin_twophase on MAIN setting ===")
    if main_block.get("filter", {}).get("valid"):
        for T in args.Ts:
            paired = main_block["step3"]["paired"].get(T, {}).get("peak_aware_vs_margin_twophase")
            if paired is None:
                continue
            print(f"\nT={T}:")
            for mk in ["outcome_acc", "decisive_pacc", "tie_acc", "log_loss"]:
                g = paired[mk]
                sig = "*" if (not np.isnan(g["p_value"]) and g["p_value"] < 0.05) else " "
                print(f"  {mk:>16}: gap={g['gap_mean']:+.4f} "
                      f"(SE={g['gap_se']:.4f}, p={g['p_value']:.3g}{sig}, "
                      f"CI95=[{g['ci95'][0]:+.4f},{g['ci95'][1]:+.4f}]) "
                      f"| peak_aware={g['a_mean']:.4f}, margin={g['b_mean']:.4f}")

    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
