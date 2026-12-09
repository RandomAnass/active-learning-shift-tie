"""Shared protocol of the experiments: splits, label budget, ridge selection, calibration, metrics, records.

    splits       four prompt-disjoint blocks: acq 0.45, ref 0.25, test 0.20, held 0.10
    budget       T = T_pilot + T_acq; the validation fold is part of the pilot
    ridge        selected once on a prompt-disjoint pilot validation fold and shared by all arms
    calibration  one temperature fitted on the pilot validation fold
    records      write_record writes every result file
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

_THREADS = os.environ.get("ORDINAL_BLAS_THREADS", "1")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

PROTOCOL_VERSION = "v2.0"
RESULTS_DIR = SCRIPTS / "results"
LOG2 = float(np.log(2.0))

# The tuning grid.  Fixed here so no caller can widen or narrow it silently.
# Extended below 1e-4 because on 7-8B encoder features at pilot sizes the
# log-loss curve is still falling at the old boundary: on SHP/qwen at
# T_fit1 = 495 every C in (1e-4 .. 10) scores ABOVE log 2, so a log-loss
# criterion drives C to whichever end of the grid is smallest.  The extra
# points make that boundary behaviour visible instead of hiding it.
C_GRID: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
LOGREG_MAX_ITER = int(os.environ.get("ORDINAL_LOGREG_MAX_ITER", "1000"))


# ===========================================================================
# S. SPLITS
# ===========================================================================

@dataclass(frozen=True)
class SplitSpec:
    """Prompt-block fractions.  The first four must sum to 1."""
    acq: float = 0.45
    ref: float = 0.25
    test: float = 0.20
    held: float = 0.10
    # Share of the acq block's PROMPTS reserved for the pilot validation fold.
    # Carving validation at prompt level rather than row level keeps the
    # tuning and temperature folds disjoint from the training prompts, which
    # row-level carving does not: two pairs under one prompt share a context.
    acq_val: float = 0.20

    def __post_init__(self) -> None:
        total = self.acq + self.ref + self.test + self.held
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"SplitSpec fractions must sum to 1, got {total}")
        if not 0.0 < self.acq_val < 1.0:
            raise ValueError("acq_val must be a fraction of the acq block")


@dataclass
class Splits:
    """Row indices of four prompt-disjoint blocks, plus per-row source labels."""
    acq: np.ndarray             # acq_fit u acq_val
    ref: np.ndarray
    test: np.ndarray
    held: np.ndarray
    source: np.ndarray          # per-row source label, aligned to the full array
    prompt_ids: np.ndarray      # per-row prompt id, aligned to the full array
    seed: int
    spec: SplitSpec
    acq_fit: np.ndarray = None  # pilot fit rows and phase-two candidates
    acq_val: np.ndarray = None  # pilot validation rows (tuning + temperature)

    def block(self, name: str) -> np.ndarray:
        return getattr(self, name)

    def restrict(self, name: str, source: str | None) -> np.ndarray:
        """Block indices, optionally restricted to one source."""
        idx = self.block(name)
        if source is None:
            return idx
        return idx[self.source[idx] == source]

    def sources(self, name: str = "acq", min_pairs: int = 100) -> list[str]:
        idx = self.block(name)
        vals, counts = np.unique(self.source[idx], return_counts=True)
        return [str(v) for v, c in zip(vals, counts) if c >= min_pairs and str(v) != ""]

    def pi(self, name: str = "test") -> dict[str, float]:
        """Source frequencies within a block."""
        idx = self.block(name)
        vals, counts = np.unique(self.source[idx], return_counts=True)
        n = counts.sum()
        return {str(v): float(c) / n for v, c in zip(vals, counts)}


def make_splits(prompt_ids: np.ndarray, source: np.ndarray, seed: int,
                spec: SplitSpec | None = None) -> Splits:
    """
    Four prompt-disjoint blocks.  Rule S-1 is enforced, not assumed.

    The permutation is drawn from a local RandomState so that calling this
    never perturbs any other stream (reseeding the global numpy RNG would make
    downstream draws depend on call order).
    """
    spec = spec or SplitSpec()
    prompt_ids = np.asarray(prompt_ids)
    source = np.asarray(source)
    if len(prompt_ids) != len(source):
        raise ValueError("prompt_ids and source must align row for row")

    uniq = np.unique(prompt_ids)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq))
    n = len(uniq)

    n_acq = int(round(n * spec.acq))
    n_ref = int(round(n * spec.ref))
    n_test = int(round(n * spec.test))
    cuts = {
        "acq": uniq[perm[:n_acq]],
        "ref": uniq[perm[n_acq:n_acq + n_ref]],
        "test": uniq[perm[n_acq + n_ref:n_acq + n_ref + n_test]],
        "held": uniq[perm[n_acq + n_ref + n_test:]],
    }

    # Rule S-1: prompt-block membership must be a partition.
    seen: set = set()
    for name, ps in cuts.items():
        s = set(ps.tolist())
        if s & seen:
            raise AssertionError(f"prompt leakage into block {name}")
        seen |= s
    if len(seen) != n:
        raise AssertionError(f"blocks cover {len(seen)} of {n} prompts")

    lookup = {}
    for name, ps in cuts.items():
        for p in ps.tolist():
            lookup[p] = name
    block_of = np.array([lookup[p] for p in prompt_ids.tolist()])

    acq_rows = np.flatnonzero(block_of == "acq")
    acq_prompts = np.unique(prompt_ids[acq_rows])
    vperm = np.random.RandomState(seed + 1).permutation(len(acq_prompts))
    n_val_p = max(1, int(round(len(acq_prompts) * spec.acq_val)))
    val_prompts = set(acq_prompts[vperm[:n_val_p]].tolist())
    is_val = np.array([p in val_prompts for p in prompt_ids[acq_rows].tolist()])

    out = Splits(
        acq=acq_rows,
        ref=np.flatnonzero(block_of == "ref"),
        test=np.flatnonzero(block_of == "test"),
        held=np.flatnonzero(block_of == "held"),
        source=source, prompt_ids=prompt_ids, seed=seed, spec=spec,
        acq_fit=acq_rows[~is_val], acq_val=acq_rows[is_val],
    )
    # Rule S-1 again, at row level.
    allrows = np.concatenate([out.acq, out.ref, out.test, out.held])
    if len(np.unique(allrows)) != len(prompt_ids):
        raise AssertionError("row-level split is not a partition")
    return out


def cross_fit_folds(splits: Splits, n_folds: int = 3, seed: int = 0
                    ) -> list[dict[str, np.ndarray]]:
    """
    Prompt-disjoint folds over acq u ref, rotated, for the cross-fitted
    misspecification estimate.  Returns n_folds dicts with keys A (reference
    fitting), B (Hessians and selection distribution), C (estimands).
    """
    pool = np.concatenate([splits.acq, splits.ref])
    pids = splits.prompt_ids[pool]
    uniq = np.unique(pids)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq))
    chunks = np.array_split(uniq[perm], n_folds)
    member = {}
    for i, ch in enumerate(chunks):
        for p in ch.tolist():
            member[p] = i
    which = np.array([member[p] for p in pids.tolist()])
    folds = []
    for i in range(n_folds):
        folds.append({
            "A": pool[which == i],
            "B": pool[which == (i + 1) % n_folds],
            "C": pool[which == (i + 2) % n_folds],
        })
    return folds


# ===========================================================================
# B. BUDGET ACCOUNTING
# ===========================================================================

@dataclass(frozen=True)
class Budget:
    T: int
    T_pilot: int
    T_val: int
    T_fit1: int
    T_acq: int

    def check(self) -> None:
        if self.T_pilot + self.T_acq != self.T:
            raise AssertionError("budget does not sum to T")
        if self.T_val + self.T_fit1 != self.T_pilot:
            raise AssertionError("pilot does not sum to T_pilot")


def make_budget(T: int, pilot_share: float = 0.33, pilot_cap: int = 2000,
                val_share: float = 0.25) -> Budget:
    """Rule B-1.  T_val is carved OUT of the pilot, never added to it."""
    T_pilot = min(pilot_cap, int(np.ceil(pilot_share * T)))
    T_val = int(np.ceil(val_share * T_pilot))
    b = Budget(T=T, T_pilot=T_pilot, T_val=T_val,
               T_fit1=T_pilot - T_val, T_acq=T - T_pilot)
    b.check()
    return b


def draw_pilot(splits: "Splits", budget: Budget, seed: int
               ) -> tuple[np.ndarray, np.ndarray]:
    """
    Common random numbers: every arm of a comparison calls this with the same
    (splits, budget, seed) and therefore receives the identical pilot.

    The T_fit1 fitting labels come from acq_fit and the T_val tuning labels from
    acq_val, which is a PROMPT-DISJOINT sub-block.  Both are charged to T.
    Returns (fit1_idx, val_idx).
    """
    rf = np.random.RandomState(seed)
    fit_pool, val_pool = splits.acq_fit, splits.acq_val
    n_f = min(budget.T_fit1, len(fit_pool))
    n_v = min(budget.T_val, len(val_pool))
    fit1 = fit_pool[rf.choice(len(fit_pool), n_f, replace=False)]
    val = val_pool[np.random.RandomState(seed + 10_000).choice(
        len(val_pool), n_v, replace=False)]
    return fit1, val


# ===========================================================================
# C. TUNING
# ===========================================================================

# Fits that hit the iteration cap are counted rather than ignored.  At the weak
# end of the grid (C = 10 gives lambda_eff = 5e-6 at n = 20k) the problem is
# close to separable in 3584 dimensions and lbfgs will exhaust max_iter.  The
# truncation acts as an implicit early-stopping penalty; it is identical across
# the arms of a paired comparison, which share C, n and solver, so it does not
# confound a contrast, but it does affect levels and must be reported.
FIT_STATS = {"n_fits": 0, "n_hit_iter_cap": 0}


def fit(Z: np.ndarray, y: np.ndarray, C: float,
        return_status: bool = False):
    """Ridge logistic, no intercept (pair-labelling sign symmetry).  Rule C-2."""
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LOGREG_MAX_ITER,
                             fit_intercept=False)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit(Z, y)
    n_iter = int(np.max(clf.n_iter_))
    capped = n_iter >= LOGREG_MAX_ITER
    FIT_STATS["n_fits"] += 1
    FIT_STATS["n_hit_iter_cap"] += int(capped)
    theta = clf.coef_.flatten()
    if return_status:
        return theta, {"n_iter": n_iter, "hit_cap": bool(capped),
                       "n": int(len(y)), "C": float(C)}
    return theta


def _log_loss(theta: np.ndarray, Z: np.ndarray, y: np.ndarray,
              tau: float = 1.0) -> float:
    m = (Z @ theta) / tau
    # log(1+exp(-m)) for y=1, log(1+exp(m)) for y=0, stably
    s = np.where(y > 0.5, -m, m)
    return float(np.mean(np.logaddexp(0.0, s)))


def select_C(Z: np.ndarray, y: np.ndarray, prompt_ids: np.ndarray,
             fit_idx: np.ndarray, val_idx: np.ndarray,
             mode: str = "task_tuned", common_C: float = 1.0,
             grid: Sequence[float] = C_GRID,
             score: str = "pairwise_acc") -> tuple[float, dict]:
    """
    Rule C-1.  Selected once per (task, seed) from PILOT LABELS ONLY, then
    frozen across every arm of the comparison.

    `score` names the criterion, and it must be the PRIMARY metric (fixed in advance) of
    the comparison.  Both criteria are always computed and recorded, whichever
    one selects, because they disagree sharply on these features: on 7-8B
    encoder embeddings at pilot sizes, held-out log loss is above log 2 for
    every ridge on the grid, so a log-loss criterion selects whichever endpoint
    is most heavily regularised and returns a model indistinguishable from the
    constant predictor (pairwise accuracy near 0.5, ||theta|| near 0).  That is
    a property of the data, not a bug, and it is reported: `degenerate` in the
    returned record is True when the log-loss winner fails to beat log 2.

    task_tuned : search `grid` under `score`.
    common_C   : return the caller's fixed C unchanged, so a mechanism
                 comparison can hold the estimator constant across arms.
    """
    if mode == "common_C":
        return float(common_C), {"mode": mode, "grid": None,
                                 "scores_log_loss": None,
                                 "scores_pairwise_acc": None,
                                 "score_used": None, "degenerate": None}
    if mode != "task_tuned":
        raise ValueError(f"unknown tuning mode {mode!r}")
    if score not in ("log_loss", "pairwise_acc"):
        raise ValueError(f"unknown scoring criterion {score!r}")

    ll, acc, norms = {}, {}, {}
    Zv, yv = Z[val_idx], y[val_idx]
    for C in grid:
        th = fit(Z[fit_idx], y[fit_idx], C)
        ll[float(C)] = _log_loss(th, Zv, yv)
        acc[float(C)] = float(np.mean(((Zv @ th) > 0) == (yv > 0.5)))
        norms[float(C)] = float(np.linalg.norm(th))
    best = (min(ll, key=ll.get) if score == "log_loss"
            else max(acc, key=acc.get))
    best_ll = min(ll.values())
    return float(best), {
        "mode": mode, "grid": list(map(float, grid)),
        "score_used": score,
        "scores_log_loss": ll, "scores_pairwise_acc": acc,
        "theta_norms": norms,
        "degenerate": bool(best_ll >= LOG2),
        "best_log_loss": float(best_ll),
        "at_grid_edge": bool(best in (min(grid), max(grid))),
        "n_fit": int(len(fit_idx)), "n_val": int(len(val_idx))}


def lambda_eff(C: float, n_fit: int) -> float:
    """
    sklearn penalises with lambda_eff = 1/(n C) on the MEAN loss, so a fixed C
    means the penalty shrinks like 1/n.  Rule C-3: every record stores this, and
    cross-budget statements quote it rather than C.
    """
    return 1.0 / (n_fit * C)


def C_for_fixed_effective_ridge(n_fit: int, lam: float = 0.05) -> float:
    """C(n) = 1/(lam n): the fixed-effective-ridge control."""
    return 1.0 / (lam * n_fit)


# ===========================================================================
# K. CALIBRATION
# ===========================================================================

def fit_temperature(theta: np.ndarray, Z: np.ndarray, y: np.ndarray) -> float:
    """
    One scalar, fitted on held-out labels.  Writing beta = 1/tau, the objective

        L(beta) = mean log(1 + exp(-beta t)),   t = (2y-1) * theta'z

    is convex in beta on [0, inf) with L(0) = log 2 and
    L'(0) = -mean(t)/2.  So the minimiser is interior exactly when
    mean(t) > 0, and is beta = 0 (tau = inf, the constant predictor) otherwise.
    That case is a real answer, not a failure: it says the fitted direction
    carries no usable signal on the validation labels, and evaluate() then
    reports log loss = log 2 with beats_constant = False.

    A Newton iteration can halve beta toward zero when the proposed step
    overshoots, silently returning tau = 1.7e10 on models whose accuracy is
    0.60.  This uses a bracketed convex search on log beta instead, which cannot
    do that.
    """
    from scipy.optimize import minimize_scalar

    m = Z @ theta
    t = np.where(y > 0.5, 1.0, -1.0) * m
    t = t[np.isfinite(t)]
    if len(t) == 0 or np.allclose(t, 0.0) or float(np.mean(t)) <= 0.0:
        return float("inf")

    def obj(log_beta: float) -> float:
        return float(np.mean(np.logaddexp(0.0, -np.exp(log_beta) * t)))

    # Bracket generously: beta from 1e-6 to 1e6 covers any plausible rescaling.
    res = minimize_scalar(obj, bounds=(-14.0, 14.0), method="bounded",
                          options={"xatol": 1e-8})
    beta = float(np.exp(res.x))
    if not np.isfinite(beta) or beta <= 0:
        return float("inf")
    # Never return a temperature that is worse than the constant predictor.
    if obj(res.x) >= LOG2:
        return float("inf")
    return float(1.0 / beta)


# ===========================================================================
# M. METRICS
# ===========================================================================

def _ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Equal-mass binned expected calibration error."""
    order = np.argsort(p)
    p, y = p[order], y[order]
    bins = np.array_split(np.arange(len(p)), n_bins)
    e = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        e += len(b) / len(p) * abs(float(p[b].mean()) - float(y[b].mean()))
    return float(e)


def evaluate(theta: np.ndarray, tau: float, Z: np.ndarray, y: np.ndarray,
             theta_ref: np.ndarray | None = None,
             H_test: np.ndarray | None = None,
             n_labels_charged: int | None = None,
             C_selected: float | None = None,
             n_fit: int | None = None) -> dict:
    """
    The one metric dict.  Always fully populated.  Rule M-1: excess_log_loss_cal
    and quad_risk are the theory-facing estimands.
    """
    from scipy.special import expit
    m = Z @ theta
    p_raw = expit(m)
    p_cal = expit(m / tau) if np.isfinite(tau) else np.full_like(p_raw, 0.5)

    acc = float(np.mean((m > 0) == (y > 0.5)))
    ll_raw = _log_loss(theta, Z, y, 1.0)
    ll_cal = LOG2 if not np.isfinite(tau) else _log_loss(theta, Z, y, tau)

    out = {
        "pairwise_acc": acc,
        "log_loss_raw": ll_raw,
        "log_loss_cal": ll_cal,
        "brier_raw": float(np.mean((p_raw - y) ** 2)),
        "brier_cal": float(np.mean((p_cal - y) ** 2)),
        "ece_raw": _ece(p_raw, y),
        "ece_cal": _ece(p_cal, y),
        "acc_constant": 0.5,
        "acc_majority": float(max(y.mean(), 1.0 - y.mean())),
        "acc_signflip": float(np.mean((m < 0) == (y > 0.5))),
        "log_loss_constant": LOG2,
        "beats_constant": bool(ll_cal < LOG2),
        "theta_norm": float(np.linalg.norm(theta)),
        "tau": float(tau),
        "n_test": int(len(y)),
    }
    if theta_ref is not None:
        ll_ref_raw = _log_loss(theta_ref, Z, y, 1.0)
        out["log_loss_ref"] = ll_ref_raw
        out["excess_log_loss_raw"] = ll_raw - ll_ref_raw
        out["excess_log_loss_cal"] = ll_cal - ll_ref_raw
        d = theta - theta_ref
        if H_test is not None:
            out["quad_risk"] = float(0.5 * d @ H_test @ d)
        out["param_dist"] = float(np.linalg.norm(d))
    if n_labels_charged is not None:
        out["n_labels_charged"] = int(n_labels_charged)
    if C_selected is not None:
        out["C_selected"] = float(C_selected)
        if n_fit:
            out["lambda_eff"] = lambda_eff(float(C_selected), int(n_fit))
    return out


def test_hessian(theta_ref: np.ndarray, Z: np.ndarray,
                 max_rows: int = 20000, seed: int = 0) -> np.ndarray:
    """
    Evaluation Hessian of the local quadratic risk at theta_ref,
    H = E[ p(1-p) z z' ], subsampled for cost.  This is the H that turns a
    parameter error into the risk the theory bounds.
    """
    rng = np.random.RandomState(seed)
    if len(Z) > max_rows:
        Z = Z[rng.choice(len(Z), max_rows, replace=False)]
    m = Z @ theta_ref
    w = 1.0 / (1.0 + np.exp(-m))
    w = w * (1.0 - w)
    return (Z * w[:, None]).T @ Z / len(Z)


# ===========================================================================
# D. DIAGNOSTIC PRIMITIVES
# ===========================================================================

def R_F(d: float, alpha: float, eta_perp: float, chi_nu: float,
        rho_perp: float) -> float:
    """
    The diagnostic ratio, as a function of a dimension argument.  Proposition 1
    is proved with d = r (the truncation rank); d = d_eff is the plug-in.
    """
    denom = 1.0 / alpha + (d - 1.0) * eta_perp / (
        alpha * eta_perp + (1.0 - alpha) * chi_nu * rho_perp)
    return float(d / denom)


def primitives(Z_pilot: np.ndarray, theta: np.ndarray, band_idx: np.ndarray,
               alpha: float, rank: int, chi_nu: float | None = 1.0,
               tau: float | Sequence[float] = 1.0):
    """
    Diagnostic primitives.  `tau` may be a sequence, in which case the geometry
    (Gram, truncated basis, covariances) is built once and only the Fisher
    weights are recomputed per temperature, and a list of dicts is returned in
    the same order.  The raw-versus-calibrated comparison needs both
    and they differ only in the weight, so sharing the basis halves its cost.
    """
    taus = [tau] if np.isscalar(tau) else list(tau)
    out = _primitives_multi(Z_pilot, theta, band_idx, alpha, rank, chi_nu, taus)
    return out[0] if np.isscalar(tau) else out


def _primitives_multi(Z_pilot: np.ndarray, theta: np.ndarray,
                      band_idx: np.ndarray, alpha: float, rank: int,
                      chi_nu: float | None, taus: Sequence[float]) -> list[dict]:
    """
    All of d, r, d_eff, eta_perp, rho_perp (two estimators), R_F(r), R_F(d_eff),
    both decisions, and pilot_stable.  Rule D-1 and D-2.

    Fisher weights use the CALIBRATED logits (tau), because lambda_nu is a
    function of the fitted logit scale and at weak ridge that scale is set by
    the regulariser rather than by the data.
    """
    n, d_ambient = Z_pilot.shape
    Sigma = Z_pilot.T @ Z_pilot / n
    tr1 = float(np.trace(Sigma))
    tr2 = float(np.sum(Sigma * Sigma))
    d_eff = tr1 * tr1 / tr2 if tr2 > 0 else float("nan")

    # Rank-truncated support.
    evals, evecs = np.linalg.eigh(Sigma)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    r = int(min(rank, np.sum(evals > 1e-12)))
    U = evecs[:, :r]

    # Truth-aligned split inside the truncated support.
    th_r = U.T @ theta
    nrm = np.linalg.norm(th_r)
    u = th_r / nrm if nrm > 0 else np.zeros(r)
    P_par = np.outer(u, u)
    P_perp = np.eye(r) - P_par

    Zr = Z_pilot @ U
    S = Zr.T @ Zr / n

    lam_star = 0.25                   # max of p(1-p) for the binary link
    Spp = P_perp @ S @ P_perp
    tr_Spp = float(np.trace(Spp))

    # Selection coverage does not depend on the temperature.
    Zb = Z_pilot[band_idx] @ U
    Sb = P_perp @ (Zb.T @ Zb / max(len(band_idx), 1)) @ P_perp
    rho_trace = float(np.trace(Sb) / tr_Spp) if tr_Spp > 0 else float("nan")
    # Worst-direction coverage: the smallest generalised eigenvalue of Sb
    # against Spp, taken ON THE SUPPORT of Spp.  Forming pinv(sqrtm(Spp)) and
    # eigendecomposing the whole r x r product instead returns values well below
    # 1 on an ill-conditioned perpendicular block even when Sb == Spp -- i.e. it
    # reports poor coverage for a band that is the entire pool.  Restricting to
    # the support first makes the identity exact.
    ev, EV = np.linalg.eigh(Spp)
    keep = ev > max(float(ev.max()), 0.0) * 1e-10
    if keep.sum() == 0:
        rho_min = float("nan")
    else:
        B = EV[:, keep] / np.sqrt(ev[keep])        # Spp-whitening on its support
        g = np.linalg.eigvalsh(B.T @ Sb @ B)
        rho_min = float(np.min(g))

    # chi_nu is the band's scalar Fisher alignment, lambda(xi_band)/lambda_max.
    # Passing chi_nu = 1 asserts the band sits exactly at the information peak,
    # which is right for a narrow zero-margin slab and wrong for anything wider:
    # a band equal to the whole pool has the POOL's average Fisher weight, so
    # chi_nu there is eta_perp, not 1.  Getting this wrong makes R_F largest
    # exactly where the band buys nothing.  chi_nu=None estimates it from the
    # band itself.
    estimate_chi = chi_nu is None

    from scipy.special import expit

    results = []
    for tau_i in taus:
        m = (Zr @ th_r) / float(tau_i)
        w = expit(m)                  # stable at large |m|
        w = w * (1.0 - w)             # Bradley-Terry Fisher weight
        H = (Zr * w[:, None]).T @ Zr / n
        Hpp = P_perp @ H @ P_perp
        denom = lam_star * tr_Spp
        eta_perp = float(np.trace(Hpp) / denom) if denom > 0 else float("nan")

        if estimate_chi:
            mb = (Zb @ th_r) / float(tau_i)
            wb = expit(mb)
            chi_i = float(np.mean(wb * (1.0 - wb)) / lam_star)
        else:
            chi_i = float(chi_nu)

        rf_r = R_F(float(r), alpha, eta_perp, chi_i, rho_min)
        rf_deff = R_F(float(d_eff), alpha, eta_perp, chi_i, rho_min)
        results.append({
            "d": int(d_ambient), "r": r, "d_eff": float(d_eff),
            "eta_perp": eta_perp, "rho_perp_trace": rho_trace,
            "rho_perp_min": rho_min, "chi_nu": chi_i,
            "alpha": float(alpha),
            "R_F_r": rf_r, "R_F_deff": rf_deff,
            "R_F_bound": float(alpha * abs(r - d_eff)),
            "decision_r": "GO" if rf_r > 1 else "NO",
            "decision_deff": "GO" if rf_deff > 1 else "NO",
            "decisions_agree": bool((rf_r > 1) == (rf_deff > 1)),
            "pilot_stable": bool(n > r),
            "tau_used": float(tau_i),
        })
    return results


def _sqrtm_psd(A: np.ndarray) -> np.ndarray:
    ev, V = np.linalg.eigh(A)
    ev = np.clip(ev, 0.0, None)
    return (V * np.sqrt(ev)) @ V.T


# ===========================================================================
# INFERENCE: pairing, hierarchical bootstrap, Shapley, multiplicity
# ===========================================================================

def seed_schedule(n_seeds: int, seed_base: int) -> list[int]:
    return [seed_base + i for i in range(n_seeds)]


def paired_t(diff: Sequence[float]) -> dict:
    d = np.asarray(diff, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2 or d.std(ddof=1) == 0:
        return {"mean": mean, "ci": [mean, mean], "p": float("nan"), "n": n,
                "n_pos": int((d > 0).sum())}
    se = float(d.std(ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    t, p = stats.ttest_rel(d, np.zeros(n))
    return {"mean": mean, "ci": [mean - tcrit * se, mean + tcrit * se],
            "p": float(p), "n": n, "n_pos": int((d > 0).sum())}


def hier_bootstrap(per_seed_per_prompt: list[np.ndarray], n_boot: int = 10000,
                   seed: int = 0, stat: Callable | None = None) -> dict:
    """
    Resample seeds with replacement, and prompts with replacement WITHIN each
    resampled seed.  `per_seed_per_prompt[s]` holds the per-prompt (or per-pair)
    contributions for seed s.  Two levels of noise, not one.
    """
    rng = np.random.RandomState(seed)
    stat = stat or (lambda x: float(np.mean(x)))
    S = len(per_seed_per_prompt)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        si = rng.randint(0, S, S)
        vals = []
        for s in si:
            arr = per_seed_per_prompt[s]
            vals.append(arr[rng.randint(0, len(arr), len(arr))])
        draws[b] = stat(np.concatenate(vals))
    return {"mean": float(draws.mean()),
            "ci": [float(np.percentile(draws, 2.5)),
                   float(np.percentile(draws, 97.5))]}


def shapley_factorial(P: Sequence[float], R: Sequence[float],
                      Q: Sequence[float], F: Sequence[float],
                      n_boot: int = 10000, seed: int = 0) -> dict:
    """
    Symmetric (two-factor Shapley) decomposition of the factorial.

        A = R - P        between-source allocation, raw
        S = Q - P        within-source selection, raw
        I = F - R - Q + P  interaction
        Tot = F - P = A + S + I     (exact, per seed)

        E_alloc = A + I/2 ,  E_sel = S + I/2 ,  E_alloc + E_sel = Tot

    Shares are bootstrapped as a RATIO over resampled seeds, not as a ratio of
    two separately averaged quantities.
    """
    P, R, Q, F = map(lambda v: np.asarray(v, float), (P, R, Q, F))
    A, S = R - P, Q - P
    Tot = F - P
    I = Tot - A - S
    E_alloc, E_sel = A + I / 2.0, S + I / 2.0

    rng = np.random.RandomState(seed)
    n = len(P)
    sh_a = np.empty(n_boot)
    sh_s = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.randint(0, n, n)
        tot = Tot[i].mean()
        if abs(tot) < 1e-12:
            sh_a[b] = sh_s[b] = np.nan
            continue
        sh_a[b] = E_alloc[i].mean() / tot
        sh_s[b] = E_sel[i].mean() / tot

    def _ci(v):
        v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]

    return {
        "total": paired_t(Tot),
        "alloc_raw": paired_t(A), "select_raw": paired_t(S),
        "interaction": paired_t(I),
        "E_alloc": paired_t(E_alloc), "E_select": paired_t(E_sel),
        "share_alloc": float(E_alloc.mean() / Tot.mean()),
        "share_select": float(E_sel.mean() / Tot.mean()),
        "share_alloc_ci": _ci(sh_a), "share_select_ci": _ci(sh_s),
        "residual_max": float(np.max(np.abs(Tot - A - S - I))),
    }


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni.  Family membership is the caller's chosen set."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, rejected_so_far = {}, True
    for i, (k, p) in enumerate(items):
        thresh = alpha / (m - i)
        rejected_so_far = rejected_so_far and (p <= thresh)
        out[k] = {"p": float(p), "threshold": float(thresh),
                  "p_adj": float(min(1.0, max(q * (m - j) for j, (_, q)
                                              in enumerate(items[:i + 1])))),
                  "reject": bool(rejected_so_far)}
    return out


def bh_fdr(pvals: dict[str, float], q: float = 0.05) -> dict[str, dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    crit = [(i + 1) / m * q for i in range(m)]
    kmax = -1
    for i, (_, p) in enumerate(items):
        if p <= crit[i]:
            kmax = i
    out = {}
    for i, (k, p) in enumerate(items):
        out[k] = {"p": float(p), "reject": bool(i <= kmax),
                  "p_adj": float(min(1.0, p * m / (i + 1)))}
    return out


# ===========================================================================
# O. OUTPUT
# ===========================================================================

def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(SCRIPTS),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def write_record(run_id: str, cell: dict, config: dict, per_seed: list[dict],
                 summary: dict, script: str, started: float,
                 out_dir: Path | None = None) -> Path:
    """The only writer.  Rule O."""
    import time
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rec = {
        "protocol_version": PROTOCOL_VERSION,
        "run_id": run_id,
        "cell": cell,
        "config": config,
        "per_seed": per_seed,
        "summary": summary,
        "provenance": {
            "git_sha": _git_sha(),
            "script": script,
            "argv": sys.argv,
            "started": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
            "elapsed_sec": time.time() - started,
        },
    }
    out_dir = out_dir or RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = cell.get("tag") or f"{cell.get('dataset','?')}_{cell.get('encoder','?')}"
    path = out_dir / f"{run_id}_{tag}_{ts}.json"
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    return path


# ===========================================================================
# CELL LOADING
# ===========================================================================

# Per-cell record of how many degenerate rows load_cell dropped, so every run
# can report it rather than silently shrinking its own pool.
LOAD_STATS: dict = {}

DATASET_NAMES = {
    "shp": "stanfordnlp/SHP",
    "uf": "openbmb/UltraFeedback",
    "helpsteer3": "nvidia/HelpSteer3",
    "webgpt": "openai/webgpt_comparisons",
    "skywork": "Skywork/Skywork-Reward-Preference-80K-v0.2",
    "ppe": "lmarena-ai/PPE-Human-Preference-V1",
    "rewardbench": "allenai/reward-bench",
    "hh": "Anthropic/hh-rlhf",
    "pku": "PKU-Alignment/PKU-SafeRLHF",
}
# Source field of each dataset's metadata side-car (checked at load time).
SOURCE_FIELD = {
    "shp": "domain", "uf": "source", "helpsteer3": "domain",
    "webgpt": "q_dataset", "skywork": "source", "ppe": "language",
    "rewardbench": "category", "hh": "subset", "pku": "category",
}


def load_cell(dataset: str, encoder: str, logger=None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (Z, y, prompt_ids, source) with Z in the ORIGINAL orientation
    (chosen minus rejected) and y all ones.  Orientation randomisation is the
    caller's job via `orient`, so that it can be reseeded per seed instead of
    once per dataset.
    """
    import logging
    from config import Config
    from data_loader import get_cache_path, get_meta_path, load_cached_features

    logger = logger or logging.getLogger("protocol")
    cfg = Config()
    cfg.data.name = DATASET_NAMES.get(dataset, dataset)
    cfg.embedding.model_type = encoder

    cached = load_cached_features(get_cache_path(cfg.data, cfg.embedding), logger)
    if cached is None:
        raise FileNotFoundError(
            f"no cached features for {dataset}/{encoder}; run extract_features.py")
    Z, _, prompt_ids = cached

    meta = np.load(get_meta_path(cfg.data, cfg.embedding), allow_pickle=True)
    sk = meta["strat_key_json"]
    arr = json.loads(sk.item() if sk.ndim == 0 else str(sk))
    field = SOURCE_FIELD.get(dataset, "source")
    if arr and field not in arr[0]:
        raise KeyError(
            f"{dataset}: source field {field!r} not in metadata; "
            f"available keys are {sorted(arr[0])}")
    source = np.array([str(x.get(field, "")) for x in arr])
    if (source == "").mean() > 0.5:
        raise ValueError(
            f"{dataset}: source field {field!r} is empty on "
            f"{100*(source=='').mean():.0f}% of pairs")
    if len(source) != len(Z):
        raise RuntimeError(f"meta/feature length mismatch: {len(source)} vs {len(Z)}")
    # Drop degenerate pairs.  z = 0 happens when a long shared prompt makes
    # both responses truncate to the same max_length tokens: the pair carries
    # no information, but |theta'z| = 0 puts it at the TOP of a margin
    # selector's ordering, so leaving it in hands the active arm a block of
    # provably uninformative pairs to spend its budget on.  Non-finite rows are
    # dropped too; extraction now refuses to write them, but v1 caches predate
    # that guard.
    keep = np.isfinite(Z).all(axis=1) & (np.linalg.norm(Z, axis=1) > 0)
    n_drop = int((~keep).sum())
    if n_drop:
        Z = Z[keep]
        prompt_ids = np.asarray(prompt_ids)[keep]
        source = source[keep]
    LOAD_STATS[(dataset, encoder)] = {"n_raw": int(len(keep)), "n_dropped": n_drop,
                                      "frac_dropped": float(n_drop / max(len(keep), 1))}
    y = np.ones(len(Z))
    return Z, y, np.asarray(prompt_ids), source


def orient(Z: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Randomise pair orientation.  P(y=1 | z) = sigma(theta'z) and
    P(y=0 | -z) = sigma(theta'z), so negating a row and flipping its label is
    the same likelihood.  Reseeded per run rather than once per dataset.
    """
    rng = np.random.RandomState(seed)
    flip = rng.binomial(1, 0.5, size=len(Z)).astype(bool)
    Zo = Z.copy()
    Zo[flip] *= -1
    y = np.ones(len(Z))
    y[flip] = 0.0
    return Zo, y
