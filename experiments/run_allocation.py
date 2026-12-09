#!/usr/bin/env python
"""Source-allocation experiments under deployment shift (Table 1 and the allocation appendix).

Runs the arms of exp_alloc_design.py from the same random streams and adds:
    q_total_cf        closest feasible final counts to the deployment mixture q (count matching)
    pool_iw_realized  pool-proportional labels with weights q_k / r_k (Pool-IW)
    opt_iw_plugin     square-root counts n_k ~ q_k sqrt(a_k) from the pilot, final-count weights (Opt-IW)
    opt_iw_phase      the same with phase-specific weights
    opt_iw_ref        counts from a_k estimated on the reference block
    sandwich_a_u      unweighted counts minimizing the sandwich variance
    biasvar_u         unweighted counts minimizing placement error plus sandwich variance
Records: results/allocation_<cell>_<timestamp>.json.

Usage:
    python run_allocation.py --cells shp_qwen uf_qwen hh_qwen --T 4000 --seeds 20 --artifact-root artifacts
    --ridge-metric log_loss selects the ridge penalty by log loss instead of pairwise accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
from scipy.special import expit  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
# FLLMPT_SCRIPTS_DIR may name another directory that holds protocol.py and exp_alloc_design.py;
# by default it is this script's own directory.
_base_scripts_env = os.environ.get("FLLMPT_SCRIPTS_DIR") or str(SCRIPTS)
BASE_SCRIPTS = Path(_base_scripts_env).resolve()
if not BASE_SCRIPTS.is_absolute() or not (BASE_SCRIPTS / "protocol.py").is_file() \
        or not (BASE_SCRIPTS / "exp_alloc_design.py").is_file():
    raise RuntimeError(
        "FLLMPT_SCRIPTS_DIR must be an absolute directory containing regular "
        "protocol.py and exp_alloc_design.py files"
    )
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(BASE_SCRIPTS) not in sys.path:
    sys.path.insert(1, str(BASE_SCRIPTS))
import protocol as P  # noqa: E402
import exp_alloc_design as E  # noqa: E402
# exp_alloc_design inserts its own directory at sys.path[0].  Put this
# script's directory first again so subsequent local imports resolve here
# rather than to FLLMPT_SCRIPTS_DIR.
if str(SCRIPTS) in sys.path:
    sys.path.remove(str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS))

NEW_ARMS = ("q_total_cf", "pool_iw_realized", "opt_iw_phase", "opt_iw_plugin", "opt_iw_ref",
            "sandwich_a_u", "biasvar_u")
ARCHIVED_ARMS = ("pool_prop", "q_prop", "design", "design_orc", "margin", "q_margin", "design_ba",
                 "design_ba_orc", "pool_iw", "q_total", "pool_iw_sn", "pool_iw_clip", "pool_iw_flat",
                 "qhat10", "qhat30")
PRIMARY_CONTRASTS = (("opt_iw_plugin", "pool_iw_realized"), ("opt_iw_plugin", "q_total_cf"),
                     ("biasvar_u", "sandwich_a_u"))
PRIMARY_FINAL_ARMS = {
    "q_prop", "q_total_cf", "pool_iw_realized", "opt_iw_plugin",
    "sandwich_a_u", "biasvar_u",
}
SCHEMA_VERSION = "2.4-ridge-coherent"
DEFAULT_EIG_FLOOR_REL = 1e-4
EIG_FLOOR_REL = DEFAULT_EIG_FLOOR_REL
RIDGE_METRIC = "pairwise_acc"
SHRINK_MIN_H = 30
SHRINK_PRIOR = 64
MAX_GRADIENT_NORM_PER_WEIGHT = 5e-3
SOLVER_KKT_ABS_TOL = 1e-8
SOLVER_KKT_REL_TOL = 5e-4
SOLVER_FEAS_TOL = 2e-10
_SHARED = {}


def _stable_u32(*parts):
    """Platform-stable seed for a named source-priority stream."""
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def draw_by_source_priority(idx_by, counts, seed, arm):
    """Take prefixes of fixed per-(seed, arm, source) permutations.

    This preserves common random numbers when a floor changes another
    source's count, including at zero/interior/full-cap boundaries.
    """
    unknown = {k: v for k, v in counts.items()
               if k not in idx_by and int(v) != 0}
    if unknown:
        raise ValueError(f"positive counts for unknown sources in {arm}: {unknown}")
    selected = []
    for k in sorted(idx_by, key=str):
        pool = np.asarray(idx_by[k], dtype=int)
        raw_n = counts.get(k, 0)
        n = int(raw_n)
        if not np.isfinite(raw_n) or float(raw_n) != n:
            raise ValueError(f"noninteger count for {arm}/{k}: {raw_n}")
        if n < 0 or n > len(pool):
            raise ValueError(f"invalid count for {arm}/{k}: {n} of {len(pool)}")
        order = np.random.RandomState(
            # The string seeds the source-priority RNG; changing it changes the selected rows and the results.
            _stable_u32("FLLMPT-v9.1-source-priority", seed, arm, k)
        ).permutation(len(pool))
        selected.append(pool[order[:n]])
    out = np.concatenate(selected) if selected else np.empty(0, dtype=int)
    expected = sum(int(counts.get(k, 0)) for k in idx_by)
    if len(out) != expected:
        raise RuntimeError(f"priority draw for {arm} returned {len(out)} rows; expected {expected}")
    return out


def selection_sha256(indices):
    a = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()

# These are the targets used by the allocation grids.  A generic
# minority/midpoint heuristic is not equivalent: in particular it selects the
# wrong Anthropic HH sources.  Keeping the mapping in one place also makes this
# driver and audit_splits.py use the same estimands.
TARGETS_BY_CELL = {
    "shp_qwen": ("askhr", "legaladvice"),
    "shp_mistral": ("askacademia", "askphysics"),
    "shp_llama": ("askhr", "legaladvice"),
    "uf_qwen": ("flan_v2_cot", "truthful_qa"),
    "uf_mistral": ("flan_v2_cot", "truthful_qa"),
    "hs_qwen": ("multilingual", "code"),
    "hs_mistral": ("multilingual", "code"),
    "hs_llama": ("multilingual", "code"),
    "hh_qwen": ("harmless-base", "helpful-online"),
    "hh_mistral": ("harmless-base", "helpful-online"),
    "hh_llama": ("harmless-base", "helpful-online"),
}


def resolve_targets(cell, available, override=None):
    """Return and validate the specified targets for ``cell``."""
    targets = tuple(override) if override is not None else TARGETS_BY_CELL[cell]
    missing = [target for target in targets if target not in available]
    if missing:
        raise ValueError(
            f"{cell}: specified target(s) absent from eligible sources: {missing}; "
            f"available={sorted(available)}"
        )
    return list(targets)


def _sha(path, n=1 << 26):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _script_sha():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def array_sha256(values, dtype="<f8"):
    array = np.asarray(values, dtype=dtype)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def typed_array_sha256(values):
    """Shape/dtype-aware SHA-256 for immutable scientific arrays."""
    raw = np.asarray(values)
    array = np.ascontiguousarray(raw)
    header = json.dumps(
        {"dtype": raw.dtype.str, "shape": list(raw.shape)},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(header + b"\0" + array.tobytes(order="C")).hexdigest()


def array_manifest(arrays):
    """Shape/dtype/hash manifest for every member of an NPZ sidecar."""
    output = {}
    for name, values in arrays.items():
        raw = np.asarray(values)
        array = np.ascontiguousarray(raw)
        if raw.dtype.hasobject:
            raise TypeError(f"object dtype is forbidden in artifact field {name}")
        if raw.dtype.kind in "fc" and not np.isfinite(raw).all():
            raise ValueError(f"nonfinite artifact field {name}")
        output[name] = {
            "shape": list(raw.shape), "dtype": raw.dtype.str,
            "sha256": typed_array_sha256(raw),
        }
    return output


def json_scalar(value):
    return np.asarray(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ))


def savez_atomic(path, **arrays):
    """Write one immutable NPZ through an adjacent temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite artifact sidecar {path}")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return _sha(path)


# ----------------------------------------------------------------------------------------------
# estimators and solvers
# ----------------------------------------------------------------------------------------------
def _polish_exact(Z, y, C, w, theta0):
    """Tighten a weighted fit on the exact objective used by the experiment.

    This numerical refinement is part of record schema 2.4.  It can change the
    reported numerical solution, but not
    the objective: summed weighted logistic loss plus ``||theta||^2/(2C)``.
    The separate polish is needed because sklearn's stopping rule can leave a
    gradient residual above the experiment's stationarity gate.
    """
    from scipy.optimize import minimize as _minimize

    Zf = np.asarray(Z, dtype=float)
    yf = np.asarray(y, dtype=float)
    wf = np.ones(len(yf), dtype=float) if w is None else np.asarray(w, dtype=float)

    def fun_grad(theta):
        logits = Zf @ theta
        value = float(
            np.dot(wf, np.logaddexp(0.0, logits) - yf * logits)
            + 0.5 * np.dot(theta, theta) / C
        )
        gradient = Zf.T @ (wf * (expit(logits) - yf)) + theta / C
        return value, gradient

    result = _minimize(
        fun_grad,
        np.asarray(theta0, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=2000, ftol=1e-15, gtol=1e-9),
    )
    theta = (
        np.asarray(result.x, dtype=float)
        if np.isfinite(result.x).all()
        else np.asarray(theta0, dtype=float)
    )
    _, gradient = fun_grad(theta)
    return theta, float(np.linalg.norm(gradient)), int(result.nit), str(result.message)


def fit_w_status(Z, y, C, w):
    """Weighted ridge logistic without silently changing the estimand.

    With two positive-weight classes this uses the repository's weighted
    sklearn fit.  A one-class positive-weight sample is still a well-defined
    *regularized* logistic problem; scipy solves that same weighted objective
    directly.  Zero/invalid weight mass is an error, never an unweighted fit.
    """
    if w is None:
        # Do not polish this path: the original pilot/reference coefficients are
        # replayed against sklearn's exact stored solution.
        theta, status = P.fit(Z, y, C, return_status=True)
        gradient = Z.T @ (expit(Z @ theta) - y) + theta / C
        return theta, {
            "converged": not status["hit_cap"],
            "iterations": status["n_iter"],
            "hit_iteration_cap": status["hit_cap"],
            "gradient_norm": float(np.linalg.norm(gradient)),
            "sample_weight_sum": float(len(y)),
        }
    w = np.asarray(w, float)
    if len(w) != len(y) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("sample weights must be finite, nonnegative, and row-aligned")
    positive = w > 0
    if not positive.any() or w.sum() <= 0:
        raise ValueError("weighted fit has zero positive weight mass")
    if len(np.unique(np.asarray(y)[positive])) >= 2:
        from sklearn.linear_model import LogisticRegression
        import warnings
        classifier = LogisticRegression(
            C=C, solver="lbfgs", max_iter=P.LOGREG_MAX_ITER, fit_intercept=False
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            classifier.fit(Z, y, sample_weight=w)
        theta = classifier.coef_.flatten()
        iterations = int(np.max(classifier.n_iter_))
        hit_cap = iterations >= P.LOGREG_MAX_ITER
        theta, gradient_norm, extra_iterations, polish_message = _polish_exact(
            Z, y, C, w, theta
        )
        return theta, {
            "converged": not hit_cap and not any("conver" in str(item.message).lower() for item in caught),
            "iterations": iterations + extra_iterations,
            "hit_iteration_cap": hit_cap,
            "gradient_norm": gradient_norm,
            "sample_weight_sum": float(w.sum()),
            "warnings": [str(item.message) for item in caught],
            "polish": {"iterations": extra_iterations, "message": polish_message},
        }

    from scipy.optimize import minimize

    Zp = np.asarray(Z)[positive]
    yp = np.asarray(y, float)[positive]
    wp = w[positive]

    def fun_grad(theta):
        logits = Zp @ theta
        value = np.dot(wp, np.logaddexp(0.0, logits) - yp * logits)
        value += 0.5 * np.dot(theta, theta) / C
        grad = Zp.T @ (wp * (expit(logits) - yp)) + theta / C
        return float(value), grad

    result = minimize(fun_grad, np.zeros(Zp.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"regularized one-class weighted fit failed: {result.message}")
    theta = np.asarray(result.x)
    _, gradient = fun_grad(theta)
    return theta, {
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "hit_iteration_cap": False,
        "gradient_norm": float(np.linalg.norm(gradient)),
        "sample_weight_sum": float(w.sum()),
        "optimizer_message": str(result.message),
    }


def fit_w(Z, y, C, w):
    return fit_w_status(Z, y, C, w)[0]


def require_fit_status(status, label):
    """Fail closed on solver failure, iteration caps, or a gross stationarity error."""
    mass = float(status.get("sample_weight_sum", 0.0))
    gradient = float(status.get("gradient_norm", float("inf")))
    scaled = gradient / max(mass, 1.0)
    if (not status.get("converged", False)
            or status.get("hit_iteration_cap", False)
            or not np.isfinite(gradient)
            or scaled > MAX_GRADIENT_NORM_PER_WEIGHT):
        raise RuntimeError(
            f"{label} fit failed acceptance: converged={status.get('converged')}, "
            f"hit_cap={status.get('hit_iteration_cap')}, gradient_norm={gradient}, "
            f"gradient_norm_per_weight={scaled}"
        )
    status["gradient_norm_per_weight"] = float(scaled)
    status["gradient_norm_per_weight_threshold"] = MAX_GRADIENT_NORM_PER_WEIGHT
    return status


def eig_floor_diagnostics(H, rel=None):
    """Spectrum diagnostics only; never used on the numerical design path.

    This intentionally performs a second eigendecomposition after ``eig_floor``
    so adding metadata cannot change any selected count or fitted model.
    """
    if rel is None:
        rel = EIG_FLOOR_REL
    Hs = (H + H.T) / 2.0
    mu = np.linalg.eigvalsh(Hs)
    largest = max(float(mu.max()), 1e-300)
    threshold = float(rel * largest)
    mask = mu < threshold
    mu_f = np.where(mask, threshold, mu)
    positive = mu[mu > largest * np.finfo(float).eps * len(mu)]
    positive_mass = max(float(np.maximum(mu, 0.0).sum()), 1e-300)
    inverse = 1.0 / mu_f
    return {
        "raw_eigenvalues": [float(x) for x in mu],
        "lambda_min": float(mu.min()),
        "lambda_max": float(mu.max()),
        "floor_relative": float(rel),
        "floor_threshold": threshold,
        "n_floored": int(mask.sum()),
        "fraction_floored": float(mask.mean()),
        "numerical_positive_rank": int(len(positive)),
        "positive_condition_number": (float(positive.max() / positive.min())
                                      if len(positive) else None),
        "floored_condition_number": float(mu_f.max() / mu_f.min()),
        "effective_rank_positive": (float(positive.sum() ** 2 / np.square(positive).sum())
                                    if len(positive) else 0.0),
        "added_curvature_ratio": float(np.maximum(threshold - mu, 0.0).sum()
                                       / positive_mass),
        "inverse_mass_share_from_floored_directions": float(inverse[mask].sum()
                                                             / inverse.sum()),
        "trace_raw": float(mu.sum()),
        "trace_floored": float(mu_f.sum()),
    }


def crossfit_pilot(Zr_p, yp, pid_p, src_p, ks, q, h, C, seed):
    """q-weighted pilot fit theta_q (rows weighted q_k/h_k, mean one) and two prompt-grouped cross-fitted
    probabilities for every pilot row (RandomState(seed + 20000); a new stream, unused by the original arms)."""
    w = np.array([(q.get(k, 0.0) / h[k]) if h.get(k, 0) > 0 else 0.0 for k in src_p])
    if w.sum() > 0:
        w = w * (len(w) / w.sum())
    theta_q, full_status = fit_w_status(Zr_p, yp, C, w)
    require_fit_status(full_status, "q-weighted pilot")
    up = np.unique(pid_p)
    perm = np.random.RandomState(seed + 20_000).permutation(len(up))
    fold_of = {int(p): i % 2 for i, p in enumerate(up[perm])}
    fold = np.array([fold_of[int(p)] for p in pid_p])
    p_hat = np.empty(len(yp))
    fold_status = []
    for f in (0, 1):
        tr, te = fold != f, fold == f
        if tr.sum() <= 10 or te.sum() == 0:
            raise RuntimeError(f"cross-fit fold {f} is too small: train={tr.sum()} test={te.sum()}")
        wtr = np.asarray(w[tr], dtype=float).copy()
        if not np.isfinite(wtr).all() or wtr.sum() <= 0:
            raise RuntimeError(f"cross-fit fold {f} has invalid q-weight mass")
        wtr *= len(wtr) / wtr.sum()
        th, status = fit_w_status(Zr_p[tr], yp[tr], C, wtr)
        require_fit_status(status, f"q-weighted cross-fit fold {f}")
        status.update({
            "fold": int(f),
            "train_rows": int(tr.sum()),
            "heldout_rows": int(te.sum()),
            "normalized_weight_mass": float(wtr.sum()),
            "effective_ridge": fit_ridge_strength(C, len(wtr)),
            "train_row_sha256": selection_sha256(np.flatnonzero(tr)),
            "heldout_row_sha256": selection_sha256(np.flatnonzero(te)),
            "train_pid_sha256": typed_array_sha256(np.asarray(pid_p[tr]).astype(str)),
            "heldout_pid_sha256": typed_array_sha256(np.asarray(pid_p[te]).astype(str)),
        })
        fold_status.append(status)
        p_hat[te] = expit(Zr_p[te] @ th)
    return theta_q, p_hat, w, {"full_fit": full_status, "folds": fold_status}


def pilot_blocks(Zr_p, yp, src_p, ks, p_hat):
    """Per-source Hessian H_k, mean score psibar_k, centered score covariance V_k (rank-64 space), counts h_k,
    and the pooled centered covariance.

    Inputs are promoted before accumulation.  This schema-2.4
    numerical correction can alter last-bit design quantities when a cache
    arrives in float32; it makes every stored mixture identity a float64
    identity rather than mixing accumulation precisions.
    """
    Zr_p = np.asarray(Zr_p, dtype=np.float64)
    yp = np.asarray(yp, dtype=np.float64)
    p_hat = np.asarray(p_hat, dtype=np.float64)
    r = Zr_p.shape[1]
    psi_all = Zr_p * (p_hat - yp)[:, None]
    H, psibar, V, h = {}, {}, {}, {}
    for k in ks:
        m = src_p == k
        n = int(m.sum()); h[k] = n
        if n == 0:
            H[k] = np.zeros((r, r)); psibar[k] = np.zeros(r); V[k] = np.zeros((r, r)); continue
        wk = p_hat[m] * (1.0 - p_hat[m])
        H[k] = (Zr_p[m] * wk[:, None]).T @ Zr_p[m] / n
        psi = psi_all[m]; pb = psi.mean(0); psibar[k] = pb
        V[k] = ((psi - pb).T @ (psi - pb)) / max(n - 1, 1)
    pb = psi_all.mean(0)
    Vpool = ((psi_all - pb).T @ (psi_all - pb)) / max(len(yp) - 1, 1)
    return H, psibar, V, h, Vpool


def blocks_at(Zr_p, yp, src_p, ks, theta):
    """H_k and centered V_k evaluated in-sample at a given theta (used inside the sandwich optimizers)."""
    p = expit(Zr_p @ theta)
    H, _, V, _, _ = pilot_blocks(Zr_p, yp, src_p, ks, p)
    return H, V


def fit_ridge_strength(C, n_fit):
    """Curvature added by sklearn's L2 penalty to the mean loss.

    LogisticRegression/lbfgs minimizes a summed loss plus
    ``||theta||^2/(2C)``.  With unweighted rows, or mean-one sample weights,
    division by the fitted weight mass therefore adds ``1/(C*n_fit) I`` to
    the mean-loss Hessian.
    """
    if not np.isfinite(C) or C <= 0 or int(n_fit) != n_fit or n_fit <= 0:
        raise ValueError(f"invalid C/n_fit for ridge strength: C={C}, n_fit={n_fit}")
    return 1.0 / (float(C) * int(n_fit))


def ridge_iw_kernel(Hq_raw, ridge):
    """Return B_q^{-1} H_q B_q^{-1}, B_q=H_q+ridge I.

    For source-IW, ``tr(V_k @ kernel)`` is the deployment-risk variance
    coefficient of source k for the actual penalized estimator.  It replaces
    the unpenalized shortcut ``tr(V_k H_q^{-1})``, which is invalid once the
    bread differs from the raw deployment-risk curvature.
    """
    Hq = (np.asarray(Hq_raw) + np.asarray(Hq_raw).T) / 2.0
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError(f"ridge must be finite and positive, got {ridge}")
    bread_inv = np.linalg.inv(Hq + ridge * np.eye(Hq.shape[0]))
    return bread_inv @ Hq @ bread_inv, bread_inv


def a_hat_values(V, Vpool, h, Hq_raw, ridge, ks):
    kernel, _ = ridge_iw_kernel(Hq_raw, ridge)
    a = {k: float(np.sum(V[k] * kernel.T)) for k in ks}
    a_pool = float(np.sum(Vpool * kernel.T))
    a_t = {}
    for k in ks:
        if h[k] < SHRINK_MIN_H:
            g = h[k] / (h[k] + SHRINK_PRIOR)
            a_t[k] = g * a[k] + (1 - g) * a_pool
        else:
            a_t[k] = a[k]
        a_t[k] = max(a_t[k], 0.0)
        assert np.isfinite(a_t[k])
    return a, a_t, a_pool


def obj_sep(coef, n, ks):
    v = 0.0
    for k in ks:
        if coef[k] > 0:
            if n[k] <= 0:
                return np.inf
            v += coef[k] / n[k]
    return v


def validate_final_counts(n, h, capacity, total, ks, label):
    if set(n) != set(ks) or set(h) != set(ks) or set(capacity) != set(ks):
        raise ValueError(f"{label}: source-key mismatch")
    if sum(int(n[k]) for k in ks) != int(total):
        raise ValueError(f"{label}: final counts do not sum to {total}: {n}")
    for k in ks:
        if int(n[k]) != n[k] or n[k] < h[k] or n[k] > h[k] + capacity[k]:
            raise ValueError(
                f"{label}: infeasible final count for {k}: {n[k]} not in "
                f"[{h[k]}, {h[k] + capacity[k]}]"
            )


def exchange_improve(n, h, A, ks, objective, tol=1e-12, max_rounds=10_000):
    """Feasible one-label exchanges until none improves the objective. Returns (n, n_moves)."""
    n = dict(n); cur = objective(n); moves = 0
    for _ in range(max_rounds):
        best = None
        for i in ks:
            if n[i] - 1 < h[i]:
                continue
            for j in ks:
                if j == i or n[j] + 1 > h[j] + A[j]:
                    continue
                m = dict(n); m[i] -= 1; m[j] += 1
                v = objective(m)
                if v < cur - tol and (best is None or v < best[0]):
                    best = (v, m)
        if best is None:
            break
        cur, n = best; moves += 1
    return n, moves


def best_one_exchange_delta(n, h, A, ks, objective):
    """Smallest objective change among feasible one-label exchanges."""
    current = float(objective(n))
    best = float("inf")
    for donor in ks:
        if n[donor] <= h[donor]:
            continue
        for receiver in ks:
            if receiver == donor or n[receiver] >= h[receiver] + A[receiver]:
                continue
            candidate = dict(n)
            candidate[donor] -= 1
            candidate[receiver] += 1
            best = min(best, float(objective(candidate)) - current)
    return 0.0 if not np.isfinite(best) else float(best)


def greedy_counts(coef, h, A, T_tot, ks):
    """Exact integer minimizer of sum_k coef_k / n_k under floors h, caps h + A, sum n = T_tot (equal costs)."""
    n = {k: int(h[k]) for k in ks}
    for k in sorted(ks, key=lambda k: -coef[k]):     # a positive-q source with no pilot rows gets its first label
        if sum(n.values()) < T_tot and coef[k] > 0 and n[k] == 0 and A[k] > 0:
            n[k] = 1
    while sum(n.values()) < T_tot:
        elig = [k for k in ks if n[k] < h[k] + A[k]]
        if not elig:
            break
        pri = {}
        for k in elig:
            if n[k] == 0:
                pri[k] = np.inf if coef[k] > 0 else 0.0
            else:
                pri[k] = coef[k] / (n[k] * (n[k] + 1))
        if max(pri.values()) <= 0.0:
            # no positive-value source has room left: the remaining labels carry zero weight in every IW arm;
            # spread them in proportion to the remaining room (deterministic) and stop
            rem = T_tot - sum(n.values())
            room = {k: h[k] + A[k] - n[k] for k in elig}; tot = sum(room.values())
            add = {k: int(np.floor(rem * room[k] / tot)) for k in elig}
            for k in sorted(elig, key=lambda k: -(rem * room[k] / tot - add[k]))[: rem - sum(add.values())]:
                add[k] += 1
            for k in elig:
                n[k] += add[k]
            break
        kstar = max(elig, key=lambda k: pri[k])       # first source attaining the maximum
        n[kstar] += 1
    n, moves = exchange_improve(n, h, A, ks, lambda m: obj_sep(coef, m, ks))
    return n, moves


def closest_feasible(q, h, A, T_tot, ks):
    """Closest integer final counts and two distinct feasibility flags.

    ``continuous_feasible`` means the real-valued target ``T*q`` lies in the
    floor/cap box.  ``integer_exact`` means an integer allocation realizes q
    to numerical tolerance.  The former does not imply the latter whenever a
    component of ``T*q`` is nonintegral.
    """
    t = np.array([T_tot * q.get(k, 0.0) for k in ks])
    lo = np.array([float(h[k]) for k in ks]); hi = lo + np.array([float(A[k]) for k in ks])
    if hi.sum() < T_tot:      # cannot fill the budget at all; take everything
        n = {k: int(hi[i]) for i, k in enumerate(ks)}
        l1 = float(np.abs(np.array(list(n.values())) / T_tot - t / T_tot).sum())
        return n, False, False, l1, [], []

    def s(mu):
        return np.clip(t + mu, lo, hi).sum()
    a, b = -float(T_tot), float(T_tot)
    for _ in range(200):
        mid = (a + b) / 2
        if s(mid) < T_tot:
            a = mid
        else:
            b = mid
    cont = np.clip(t + (a + b) / 2, lo, hi)
    base = np.floor(cont + 1e-9).astype(int)
    base = np.maximum(base, lo.astype(int))
    rem = int(T_tot - base.sum())
    frac = cont - base
    for i in np.argsort(-frac, kind="stable"):
        if rem <= 0:
            break
        if base[i] + 1 <= hi[i]:
            base[i] += 1; rem -= 1
    for i in range(len(ks)):       # any leftover (numerical) goes wherever there is room
        while rem > 0 and base[i] + 1 <= hi[i]:
            base[i] += 1; rem -= 1
    n = {k: int(base[i]) for i, k in enumerate(ks)}
    qv = {k: q.get(k, 0.0) for k in ks}
    n, _ = exchange_improve(n, h, A, ks, lambda m: sum((m[k] / T_tot - qv[k]) ** 2 for k in ks))
    continuous_feasible = bool(np.all(t >= lo - 1e-9) and np.all(t <= hi + 1e-9))
    l1 = float(sum(abs(n[k] / T_tot - qv[k]) for k in ks))
    integer_exact = bool(l1 <= 1e-12)
    lower_active = [k for i, k in enumerate(ks) if n[k] == h[k] and t[i] < lo[i] - 1e-9]
    upper_active = [k for i, k in enumerate(ks) if n[k] == h[k] + A[k] and t[i] > hi[i] + 1e-9]
    return n, continuous_feasible, integer_exact, l1, lower_active, upper_active


def source_linear_terms(H, theta_source_rho, ks, ridge):
    """Reconstruct G_k=(H_k+rho I) theta_k^rho from common-ridge centers."""
    dim = next(iter(H.values())).shape[0]
    eye = np.eye(dim)
    return {k: (H[k] + ridge * eye) @ theta_source_rho[k] for k in ks}


def regularized_pseudo_target(r, H, G, ks, ridge):
    """One ridge-coherent map used by both placement value and derivative."""
    dim = next(iter(H.values())).shape[0]
    A = sum(r[k] * H[k] for k in ks) + ridge * np.eye(dim)
    b = sum(r[k] * G[k] for k in ks)
    return np.linalg.solve(A, b)


def directional_gradient_gate(value, grad, point, label, rtol=5e-5, atol=2e-7):
    """Compare analytic and central differences along simplex-tangent directions."""
    point = np.asarray(point, float)
    if len(point) < 2 or not np.isfinite(point).all() or np.min(point) <= 0:
        raise ValueError(f"{label}: gradient-gate point must be finite and interior")
    errs = []
    directions = []
    for index in range(len(point) - 1):
        direction = np.zeros_like(point)
        direction[index] = 1.0
        direction[-1] = -1.0
        directions.append(direction)
    directions.extend(
        np.sin((j + 1.0) * np.arange(1, len(point) + 1))
        for j in range(3)
    )
    for direction in directions:
        direction -= direction.mean()
        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            direction = np.zeros_like(point)
            direction[0], direction[-1] = 1.0, -1.0
            norm = np.linalg.norm(direction)
        direction /= norm
        eps = min(2e-6, 0.2 * float(np.min(point)))
        numeric = (value(point + eps * direction)
                   - value(point - eps * direction)) / (2.0 * eps)
        analytic = float(np.asarray(grad(point)) @ direction)
        abs_err = abs(numeric - analytic)
        scale = max(abs(numeric), abs(analytic))
        limit = atol + rtol * scale
        rel_err = abs_err / max(scale, 1e-12)
        if not np.isfinite(abs_err) or abs_err > limit:
            raise RuntimeError(
                f"{label} gradient gate failed: analytic={analytic}, "
                f"numeric={numeric}, abs_error={abs_err}, "
                f"relative_error={rel_err}, tolerance={limit}"
            )
        errs.append(float(rel_err))
    return max(errs)


def placement_value_gradient(m, h, n2, T_tot, H, G, Hq_raw,
                             theta_q, ks, ridge,
                             compute_gradient=True):
    """Unpenalized deployment-risk placement expansion and exact gradient.

    ``m`` is the phase-two mixture.  The final fitting mixture is
    ``r_k=(h_k+n2*m_k)/T_tot``.  Both the value and derivative use
    ``theta(r)=(sum r_k H_k + ridge I)^{-1} sum r_k G_k``, where
    ``G_k=(H_k+ridge I)theta_k^ridge``.  Using ``H_k theta_k^ridge``
    would apply shrinkage twice.
    Because evaluation uses the unpenalized deployment loss while
    ``theta_q`` is the q-mixture ridge target, its local gradient is
    ``-ridge*theta_q``.  The first-order term must therefore be retained:
    ``-ridge*theta_q' delta + .5 delta' Hq delta``.
    """
    m = np.asarray(m, float)
    if len(m) != len(ks) or T_tot <= 0 or n2 < 0:
        raise ValueError("invalid placement dimensions or budgets")
    r = {k: (h[k] + n2 * m[i]) / T_tot for i, k in enumerate(ks)}
    theta_r = regularized_pseudo_target(r, H, G, ks, ridge=ridge)
    delta = theta_r - theta_q
    value = float(-ridge * theta_q @ delta + 0.5 * delta @ Hq_raw @ delta)
    if not compute_gradient:
        return value, None
    dim = len(theta_q)
    A = sum(r[k] * H[k] for k in ks) + ridge * np.eye(dim)
    deployment_gradient = Hq_raw @ delta - ridge * theta_q
    scale = n2 / T_tot
    rhs = np.column_stack([G[k] - H[k] @ theta_r for k in ks])
    dtheta = np.linalg.solve(A, rhs)
    gradient = scale * (deployment_gradient @ dtheta)
    return value, gradient


def sandwich_value(r, H, V, Hq, ks, ridge):
    A = sum(r[k] * H[k] for k in ks) + ridge * np.eye(Hq.shape[0])
    B = sum(r[k] * V[k] for k in ks)
    Ai = np.linalg.inv(A)
    return float(np.sum((Ai @ Hq @ Ai) * B)), Ai, B


def sandwich_grad_r(Ai, B, Hq, H, V, ks):
    """d/dr_k tr(Hq A^{-1} B A^{-1}) with blocks frozen: tr(A^{-1} Hq A^{-1} V_k) - 2 tr(A^{-1} B A^{-1} Hq A^{-1} H_k)."""
    M1 = Ai @ Hq @ Ai
    M2 = Ai @ B @ Ai @ Hq @ Ai
    return np.array([np.sum(M1 * V[k]) - 2.0 * np.sum(M2.T * H[k]) for k in ks])


def _project_capped_simplex(values, caps):
    values = np.asarray(values, dtype=float)
    caps = np.asarray(caps, dtype=float)
    if (not np.isfinite(values).all() or not np.isfinite(caps).all()
            or (caps < 0).any() or caps.sum() < 1.0 - SOLVER_FEAS_TOL):
        raise ValueError("invalid capped-simplex projection input")
    lo = float(np.min(values - caps)) - 1.0
    hi = float(np.max(values)) + 1.0
    for _ in range(200):
        midpoint = (lo + hi) / 2.0
        projected = np.clip(values - midpoint, 0.0, caps)
        if projected.sum() > 1.0:
            lo = midpoint
        else:
            hi = midpoint
    projected = np.clip(values - (lo + hi) / 2.0, 0.0, caps)
    residual = 1.0 - projected.sum()
    if abs(residual) > 5e-13:
        eligible = np.flatnonzero((projected < caps - 1e-14) if residual > 0
                                  else (projected > 1e-14))
        if not len(eligible):
            raise RuntimeError("capped-simplex projection cannot repair sum")
        projected[eligible[0]] += residual
    return projected


def kkt_residual(gradient, mixture, caps):
    """Feasible exchange KKT residual for the capped simplex."""
    gradient = np.asarray(gradient, dtype=float)
    mixture = np.asarray(mixture, dtype=float)
    caps = np.asarray(caps, dtype=float)
    donors = np.flatnonzero(mixture > SOLVER_FEAS_TOL)
    receivers = np.flatnonzero(mixture < caps - SOLVER_FEAS_TOL)
    raw = 0.0
    for donor in donors:
        for receiver in receivers:
            raw = max(raw, float(gradient[donor] - gradient[receiver]))
    scale = max(float(np.max(np.abs(gradient))), 1e-12)
    return raw, raw / scale


def solve_batch_mixture(objective_m, grad_m, starts, ks, cap_frac=None,
                        max_iter=2000):
    """Deterministic multistart SLSQP with explicit feasibility/KKT gates."""
    from scipy.optimize import minimize

    K = len(ks)
    cap = np.array([cap_frac[k] if cap_frac else 1.0 for k in ks], dtype=float)
    cap = np.minimum(cap, 1.0)
    if cap.sum() < 1.0 - SOLVER_FEAS_TOL:
        raise RuntimeError(f"batch caps cannot fill the simplex: sum={cap.sum()}")
    accepted = []
    diagnostics = []
    for start_index, m0 in enumerate(starts):
        raw = np.array([max(float(m0.get(k, 0.0)), 0.0) for k in ks])
        if raw.sum() <= 0:
            raw = np.ones(K) / K
        initial = _project_capped_simplex(raw / raw.sum(), cap)
        result = minimize(
            lambda x: float(objective_m(x)), initial,
            jac=lambda x: np.asarray(grad_m(x), dtype=float),
            method="SLSQP", bounds=[(0.0, float(value)) for value in cap],
            constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0),
                          "jac": lambda x: np.ones_like(x)}],
            options={"maxiter": int(max_iter), "ftol": 1e-13, "disp": False},
        )
        mixture = _project_capped_simplex(result.x, cap)
        gradient = np.asarray(grad_m(mixture), dtype=float)
        objective = float(objective_m(mixture))
        simplex_residual = abs(float(mixture.sum() - 1.0))
        bound_residual = max(float(np.max(-mixture)),
                             float(np.max(mixture - cap)), 0.0)
        if np.isfinite(gradient).all():
            kkt_abs, kkt_rel = kkt_residual(gradient, mixture, cap)
        else:
            kkt_abs, kkt_rel = float("inf"), float("inf")
        converged = bool(
            result.success and np.isfinite(objective)
            and np.isfinite(gradient).all()
            and simplex_residual <= SOLVER_FEAS_TOL
            and bound_residual <= SOLVER_FEAS_TOL
            and kkt_abs <= SOLVER_KKT_ABS_TOL
                + SOLVER_KKT_REL_TOL * max(float(np.max(np.abs(gradient))), 1e-12)
        )
        nullable = lambda value: float(value) if np.isfinite(value) else None
        diag = {
            "start_index": int(start_index), "iterations": int(result.nit),
            "solver_success": bool(result.success), "converged": converged,
            "message": str(result.message), "objective": nullable(objective),
            "simplex_residual": nullable(simplex_residual),
            "bound_residual": nullable(bound_residual),
            "kkt_residual_abs": nullable(kkt_abs),
            "kkt_residual_relative": nullable(kkt_rel),
        }
        diagnostics.append(diag)
        if converged:
            accepted.append((objective, mixture.copy(), gradient.copy(), diag))
    if not accepted:
        raise RuntimeError(f"no continuous allocation start passed solver gates: {diagnostics}")
    accepted.sort(key=lambda item: (item[0], item[3]["start_index"]))
    objective, mixture, gradient, best_diag = accepted[0]
    values = [item[0] for item in accepted]
    report = {
        "converged": True,
        "selected_start": int(best_diag["start_index"]),
        "accepted_starts": int(len(accepted)),
        "attempted_starts": int(len(diagnostics)),
        "multistart_spread": float(max(values) - min(values)),
        "simplex_residual": best_diag["simplex_residual"],
        "bound_residual": best_diag["bound_residual"],
        "kkt_residual_abs": best_diag["kkt_residual_abs"],
        "kkt_residual_relative": best_diag["kkt_residual_relative"],
        "gradient": [float(value) for value in gradient],
        "starts": diagnostics,
    }
    return dict(zip(ks, mixture)), objective, report


def counts_capped(m, ks, n2, A):
    """Largest-remainder rounding of n2 * m; any rounding excess over a cap moves to the source with most room."""
    n = E.counts_from_frac(m, ks, n2)
    spare = 0
    for k in ks:
        if n[k] > A[k]:
            spare += n[k] - A[k]; n[k] = A[k]
    while spare > 0:
        k = max(ks, key=lambda k: A[k] - n[k])
        if A[k] - n[k] <= 0:
            break
        n[k] += 1; spare -= 1
    return n


def weight_stats(w_raw, T_tot):
    w = np.asarray(w_raw, float)
    if len(w) != T_tot or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weight vector must be finite, nonnegative, positive-mass, and fit-aligned")
    mean_raw = float(w.mean())
    normalized = w / max(mean_raw, 1e-300)
    ess = float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300))
    return {"ess": ess, "ess_fraction": ess / T_tot,
            "max": float(normalized.max()), "p99": float(np.percentile(normalized, 99)),
            "max_raw": float(w.max()), "p99_raw": float(np.percentile(w, 99)),
            "cv": float(normalized.std() / max(normalized.mean(), 1e-300)), "mean_raw": mean_raw,
            "sum_raw": float(w.sum()),
            "raw_sha256": typed_array_sha256(np.asarray(w, dtype="<f8")),
            "normalized_sha256": typed_array_sha256(np.asarray(normalized, dtype="<f8")),
            "finite_nonneg": bool(np.isfinite(w).all() and (w >= 0).all())}


def sign_flip_p(d, n_mc=200_000, seed=0):
    """Exact two-sided sign-flip p-value for n <= 22, streamed in chunks."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.sum())
    if n == 0:
        return None
    if n <= 22:
        total = 1 << n
        extreme = 0
        bits = np.arange(n, dtype=np.uint64)
        for start in range(0, total, 1 << 16):
            stop = min(start + (1 << 16), total)
            ids = np.arange(start, stop, dtype=np.uint64)[:, None]
            signs = (((ids >> bits) & 1).astype(np.int8) * 2 - 1)
            extreme += int(np.count_nonzero(np.abs(signs @ d) >= obs - 1e-12))
        return float(extreme / total)
    rng = np.random.RandomState(seed)
    s = rng.choice([-1, 1], size=(n_mc, n)) @ d
    return float(np.mean(np.abs(s) >= obs - 1e-12))


def paired_boot_ci(d, n_boot=2000, seed=0):
    d = np.asarray(d, float); rng = np.random.RandomState(seed)
    if len(d) < 2:
        return [None, None]
    b = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def bh_adjust(p_values):
    """Benjamini--Hochberg adjusted p-values, preserving input order."""
    p = np.asarray([1.0 if value is None else float(value) for value in p_values], float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("BH inputs must be probabilities or None")
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p), dtype=float)
    out[order] = np.minimum(ranked, 1.0)
    return out.tolist()


def paired_t_nullable(values):
    """Repository paired-t summary with unavailable p-values encoded as null."""
    result = P.paired_t(np.asarray(values, dtype=float))
    for key in ("mean", "p"):
        if key in result and not np.isfinite(result[key]):
            result[key] = None
    if "ci" in result:
        result["ci"] = [float(value) if np.isfinite(value) else None
                        for value in result["ci"]]
    return result


# ----------------------------------------------------------------------------------------------
def run_seed_allocation(Z, y, pid, src, T, target, lam, seed, C_ref, synthetic=False, ba_init="q",
                dump_dir=None, verify_dir=None, artifact_dir=None):
    if Z is None:
        Z, y, pid, src = _SHARED["Z"], _SHARED["y"], _SHARED["pid"], _SHARED["src"]
    # ===================== ORIGINAL ARMS (line-for-line copy of exp_alloc_design.run_seed) =====================
    splits = P.make_splits(pid, src, seed=seed)
    if isinstance(C_ref, dict):
        C_ref = C_ref[seed]
    th_true = None
    if synthetic:
        rng_s = np.random.RandomState(seed * 71 + 3)
        rsub = splits.ref[np.random.RandomState(11).choice(
            len(splits.ref), min(20000, len(splits.ref)), replace=False)]
        th_true = P.fit(Z[rsub], y[rsub], C_ref)
        y = (rng_s.rand(len(Z)) < expit(Z @ th_true)).astype(float)
    budget = P.make_budget(T)
    fit1, val = P.draw_pilot(splits, budget, seed=seed)
    C, _ = P.select_C(Z, y, pid, fit1, val, score=RIDGE_METRIC)
    th_pilot = P.fit(Z[fit1], y[fit1], C)

    mask = np.zeros(len(Z), bool); mask[splits.acq_fit] = True; mask[fit1] = False
    cand = np.flatnonzero(mask)
    src_c = src[cand]
    ks = sorted(
        [k for k in np.unique(src_c) if (src_c == k).sum() >= 50 and k != ""],
        key=str,
    )
    idx_by = {k: cand[src_c == k] for k in ks}
    covered_candidates = sum(len(idx_by[k]) for k in ks)
    if covered_candidates != len(cand):
        excluded = {str(k): int((src_c == k).sum()) for k in np.unique(src_c)
                    if k not in ks}
        raise RuntimeError(
            f"candidate sources are not a complete partition: covered={covered_candidates}, "
            f"candidate_rows={len(cand)}, excluded={excluded}"
        )
    pi = {k: len(idx_by[k]) / covered_candidates for k in ks}
    if target not in ks:
        raise ValueError(f"target {target!r} is absent from the complete candidate source set")
    q = {k: (1 - lam) * pi[k] + lam * (1.0 if k == target else 0.0) for k in ks}
    for label, probability in (("pi", pi), ("q", q)):
        values = np.asarray([probability[k] for k in ks], dtype=float)
        if (not np.isfinite(values).all() or (values < 0).any()
                or not np.isclose(values.sum(), 1.0, rtol=0.0, atol=1e-12)):
            raise RuntimeError(f"{label} is not a finite probability vector: {probability}")

    U = E.project_basis(Z[fit1], E.RANK)
    Zr_p = Z[fit1] @ U
    th_r = U.T @ th_pilot
    Zr_c = Z[cand] @ U
    I_ks, H_ks = E.fisher_blocks(Zr_c, None, src_c, th_r, ks)
    H_q = sum(q[k] * H_ks[k] for k in ks)
    m_star, pred_design = E.solve_allocation(I_ks, H_q)

    ref = splits.ref
    rsub = ref[np.random.RandomState(11).choice(
        len(ref), min(20000, len(ref)), replace=False)]
    th_ref = P.fit(Z[rsub], y[rsub], C_ref)
    I_ko, H_ko = E.fisher_blocks(Zr_c, None, src_c, U.T @ th_ref, ks)
    H_qo = sum(q[k] * H_ko[k] for k in ks)
    m_orc, _ = E.solve_allocation(I_ko, H_qo)

    src_p = src[fit1]
    n1 = int(np.isin(src_p, ks).sum())
    pi_p = {k: float((src_p == k).sum()) / max(n1, 1) for k in ks}
    n2_pre = min(budget.T_acq, len(cand))
    yp = y[fit1]
    th_pk = {}
    for k in ks:
        mk = src_p == k
        th_pk[k] = (P.fit(Zr_p[mk], yp[mk], C) if mk.sum() >= 30 else th_r)
    th_ro = U.T @ th_ref
    src_r = src[ref]
    th_ok = {}
    for k in ks:
        rk = ref[src_r == k]
        th_ok[k] = (P.fit(Z[rk] @ U, y[rk], C_ref) if len(rk) >= 800 else th_ro)
    m_ba = E.solve_alloc_ba(I_ks, th_pk, H_q, q, pi_p, n1, n2_pre, init=ba_init)
    m_bao = E.solve_alloc_ba(I_ko, th_ok, H_qo, q, pi_p, n1, n2_pre, init=ba_init)

    if len(cand) < budget.T_acq:
        raise RuntimeError(
            f"candidate pool cannot fill acquisition budget: {len(cand)} < {budget.T_acq}"
        )
    n2 = budget.T_acq
    rng = np.random.RandomState(seed * 613 + 7)
    margins = np.abs(Z[cand] @ th_pilot)
    qcounts = E.counts_from_frac(q, ks, n2)
    qmargin = []
    for k in ks:
        want = qcounts.get(k, 0)
        if want <= 0: continue
        idxk = idx_by[k]
        mk = np.abs(Z[idxk] @ th_pilot)
        qmargin.append(idxk[np.argsort(mk, kind="stable")[:min(want, len(idxk))]])
    qmargin = np.concatenate(qmargin) if qmargin else np.array([], int)
    if len(qmargin) < n2:
        spare = np.setdiff1d(cand, qmargin, assume_unique=False)
        qmargin = np.concatenate([qmargin, spare[rng.choice(len(spare),
                                  min(n2-len(qmargin), len(spare)), replace=False)]])

    sel = {
        "pool_prop": E.draw_by_alloc(idx_by, E.counts_from_frac(pi, ks, n2), rng),
        "q_prop": E.draw_by_alloc(idx_by, E.counts_from_frac(q, ks, n2), rng),
        "design": E.draw_by_alloc(idx_by, E.counts_from_frac(m_star, ks, n2), rng),
        "design_orc": E.draw_by_alloc(idx_by, E.counts_from_frac(m_orc, ks, n2), rng),
        "margin": cand[np.argsort(margins, kind="stable")[:n2]],
        "q_margin": qmargin,
    }
    rng_ba = np.random.RandomState(seed * 613 + 104729)
    sel["design_ba"] = E.draw_by_alloc(idx_by, E.counts_from_frac(m_ba, ks, n2), rng_ba)
    sel["design_ba_orc"] = E.draw_by_alloc(idx_by, E.counts_from_frac(m_bao, ks, n2), rng_ba)
    sel["pool_iw"] = sel["pool_prop"]
    mqt = {k: max(((n1 + n2_pre) * q[k] - n1 * pi_p.get(k, 0.0)) / n2_pre, 0.0)
           for k in ks}
    tqt = sum(mqt.values())
    mqt = {k: v / max(tqt, 1e-12) for k, v in mqt.items()}
    rng_qt = np.random.RandomState(seed * 613 + 224737)
    sel["q_total"] = E.draw_by_alloc(idx_by, E.counts_from_frac(mqt, ks, n2), rng_qt)
    sel["pool_iw_sn"] = sel["pool_prop"]
    sel["pool_iw_clip"] = sel["pool_prop"]
    sel["pool_iw_flat"] = sel["pool_prop"]
    rng_qh = np.random.RandomState(seed * 613 + 424243)
    for eps, aname in ((0.1, "qhat10"), (0.3, "qhat30")):
        qh = {k: (1 - eps) * q.get(k, 0.0) + eps * pi.get(k, 0.0) for k in ks}
        sel[aname] = E.draw_by_alloc(idx_by, E.counts_from_frac(qh, ks, n2), rng_qh)
    test = splits.test
    # ===================== END ORIGINAL ARMS =====================

    # The final fits include every pilot row and every selected candidate row.
    # A source filter is therefore allowed only if it is a complete partition;
    # silently computing a smaller n1 or pi would change both the estimand and
    # the effective sklearn ridge.
    src_p = src[fit1]
    h = {k: int((src_p == k).sum()) for k in ks}
    n1 = int(sum(h.values()))
    if n1 != len(fit1):
        excluded = {str(k): int((src_p == k).sum()) for k in np.unique(src_p)
                    if k not in ks}
        raise RuntimeError(
            f"pilot sources are not a complete partition: n1={n1}, "
            f"fit1={len(fit1)}, excluded={excluded}"
        )
    missing_pilot = [k for k in ks if q[k] > 0 and h[k] <= 0]
    if missing_pilot:
        raise RuntimeError(f"positive-q sources lack pilot support: {missing_pilot}")
    test_support = {k: int((src[test] == k).sum()) for k in ks}
    missing_test = [k for k in ks if q[k] > 0 and test_support[k] < E.MIN_SOURCE_TEST]
    if missing_test:
        raise RuntimeError(
            f"positive-q sources fail MIN_SOURCE_TEST={E.MIN_SOURCE_TEST}: "
            f"{[(k, test_support[k]) for k in missing_test]}"
        )

    if verify_dir is not None:
        f = os.path.join(verify_dir, f"sel_{target}_lam{lam}_s{seed}.npz")
        d = np.load(f, allow_pickle=True)
        assert np.array_equal(d["fit1"], fit1) and np.array_equal(d["test"], test), "pilot/test mismatch"
        for a in ARCHIVED_ARMS:
            assert np.array_equal(np.asarray(d[f"arm_{a}"]), np.asarray(sel[a])), f"archived arm {a} differs from the dump"

    # ===================== NEW-ARM pilot estimates =====================
    T_tot = n1 + n2                     # rows over ks in the final fit (pilot + batch)
    rho_fit = fit_ridge_strength(C, T_tot)
    Acap = {k: int(len(idx_by[k])) for k in ks}
    pid_p = pid[fit1]
    th_q_w, p_hat, w_pilot, crossfit_status = crossfit_pilot(
        Zr_p, yp, pid_p, src_p, ks, q, h, C, seed
    )
    Hk, psibar, Vk, hk, Vpool = pilot_blocks(Zr_p, yp, src_p, ks, p_hat)
    Hq_raw = sum(q[k] * Hk[k] for k in ks)
    floor_diag = eig_floor_diagnostics(Hq_raw)
    floor_frac = floor_diag["fraction_floored"]
    a_hat, a_til, a_pool = a_hat_values(Vk, Vpool, h, Hq_raw, rho_fit, ks)
    coef = {k: q[k] ** 2 * a_til[k] for k in ks}
    n_opt, moves_opt = greedy_counts(coef, h, Acap, T_tot, ks)
    b_opt = {k: n_opt[k] - h[k] for k in ks}
    # reference-estimated a_k (diagnostic): scores of the reference fit on the reference block, centered per source
    Zr_ref = Z[ref] @ U
    p_ref = expit(Zr_ref @ th_ro)
    Hk_r, _, Vk_r, h_r, Vpool_r = pilot_blocks(Zr_ref, y[ref], src_r, ks, p_ref)
    Hq_ref_raw = sum(q[k] * Hk_r[k] for k in ks)
    floor_diag_ref = eig_floor_diagnostics(Hq_ref_raw)
    floor_frac_ref = floor_diag_ref["fraction_floored"]
    a_ref, a_ref_t, _ = a_hat_values(
        Vk_r, Vpool_r, {k: max(h_r[k], SHRINK_MIN_H) for k in ks},
        Hq_ref_raw, rho_fit, ks
    )
    a_ref_common = dict(a_ref)
    coef_ref = {k: q[k] ** 2 * a_ref[k] for k in ks}
    n_ref, _ = greedy_counts(coef_ref, h, Acap, T_tot, ks)
    b_ref = {k: n_ref[k] - h[k] for k in ks}
    # closest-feasible final-q counts
    n_cf, q_continuous, q_integer_exact, l1_cf, lo_act, hi_act = closest_feasible(
        q, h, Acap, T_tot, ks
    )
    b_cf = {k: n_cf[k] - h[k] for k in ks}
    # Refit every nuisance/center estimator with status reporting.  The first
    # two fits duplicate the original pilot/reference fits solely to bind their solver
    # status; their coefficients must be byte-identical up to floating-point
    # equality before the design proceeds.
    th_pilot_check, pilot_fit_status = fit_w_status(Z[fit1], y[fit1], C, None)
    if not np.array_equal(th_pilot_check, th_pilot):
        raise RuntimeError("status refit differs from archived pilot coefficient")
    require_fit_status(pilot_fit_status, "archived pilot")
    th_ref_check, reference_fit_status = fit_w_status(Z[rsub], y[rsub], C_ref, None)
    if not np.array_equal(th_ref_check, th_ref):
        raise RuntimeError("status refit differs from archived reference coefficient")
    require_fit_status(reference_fit_status, "reference")

    reference_source_fit_status = {}
    for k in ks:
        rk = ref[src_r == k]
        if len(rk) >= 800:
            check, status = fit_w_status(Z[rk] @ U, y[rk], C_ref, None)
            if not np.array_equal(check, th_ok[k]):
                raise RuntimeError(f"reference source status refit differs for {k}")
            require_fit_status(status, f"reference source {k}")
            reference_source_fit_status[k] = {"mode": "source_fit", **status}
        else:
            reference_source_fit_status[k] = {
                "mode": "reference_global_fallback", "source_rows": int(len(rk)),
                "reason": "fewer than 800 reference rows",
            }

    # Sandwich A-optimal and bias-variance batch mixtures.  Hk and Vk are the
    # cross-fitted pilot plug-in blocks and remain fixed throughout the
    # optimization.  Hq_raw is the unpenalized deployment-risk metric.  Every
    # inverse uses the same rho_fit=1/(C*N_fit) as the final sklearn fit; the
    # reported eigenvalue threshold is diagnostic only and cannot change a
    # selected row.  Refit source targets at that common mean-loss ridge so
    # source-specific pilot sizes do not silently change their penalty.
    common_C = C * T_tot / len(yp)
    th_r_common, common_fit_status = fit_w_status(Zr_p, yp, common_C, None)
    require_fit_status(common_fit_status, "pooled common-ridge center")
    th_pk_common = {}
    source_fit_status = {}
    for k in ks:
        mk = src_p == k
        if mk.sum() >= SHRINK_MIN_H:
            source_C = C * T_tot / int(mk.sum())
            th_pk_common[k], status = fit_w_status(
                Zr_p[mk], yp[mk], source_C, None
            )
            require_fit_status(status, f"source common-ridge center {k}")
            source_fit_status[k] = {
                "mode": "source_fit", "source_rows": int(mk.sum()),
                "effective_ridge": fit_ridge_strength(source_C, int(mk.sum())),
                **status,
            }
        else:
            th_pk_common[k] = th_r_common.copy()
            source_fit_status[k] = {
                "mode": "pooled_common_ridge_fallback",
                "source_rows": int(mk.sum()),
                "reason": f"fewer than {SHRINK_MIN_H} pilot rows",
                "effective_ridge": rho_fit,
            }
    G_common = source_linear_terms(Hk, th_pk_common, ks, ridge=rho_fit)
    th_q_loc = regularized_pseudo_target(q, Hk, G_common, ks, ridge=rho_fit)
    c = n2 / T_tot

    def r_of(m):
        return {k: (h[k] + n2 * m[i]) / T_tot for i, k in enumerate(ks)}

    def sandwich_obj(m):
        r = r_of(m)
        v, _, _ = sandwich_value(r, Hk, Vk, Hq_raw, ks, ridge=rho_fit)
        return v / (2.0 * T_tot)

    def sandwich_grad(m):
        r = r_of(m)
        _, Ai, B = sandwich_value(r, Hk, Vk, Hq_raw, ks, ridge=rho_fit)
        return c * sandwich_grad_r(Ai, B, Hq_raw, Hk, Vk, ks) / (2.0 * T_tot)

    def bias_val(m):
        return placement_value_gradient(
            m, h, n2, T_tot, Hk, G_common, Hq_raw, th_q_loc, ks, rho_fit,
            compute_gradient=False
        )[0]

    def bias_grad(m):
        return placement_value_gradient(
            m, h, n2, T_tot, Hk, G_common, Hq_raw, th_q_loc, ks, rho_fit
        )[1]

    uniform_gate = np.ones(len(ks)) / len(ks)
    q_gate = 0.9 * np.array([q[k] for k in ks]) + 0.1 * uniform_gate
    pi_gate = 0.9 * np.array([pi[k] for k in ks]) + 0.1 * uniform_gate
    gradient_gate_error = max(
        directional_gradient_gate(
            bias_val, bias_grad, point,
            f"bias placement seed={seed} target={target} lambda={lam} point={point_name}"
        )
        for point_name, point in (("uniform", uniform_gate), ("q-interior", q_gate),
                                  ("pi-interior", pi_gate))
    )

    starts = [dict(zip(ks, np.ones(len(ks)) / len(ks))), dict(q), dict(pi), dict(m_star),
              {k: max(T_tot * q[k] - h[k], 0.0) + 1e-6 for k in ks}]
    cap_frac = {k: Acap[k] / n2 for k in ks}
    m_sw, v_sw, solver_sw = solve_batch_mixture(
        sandwich_obj, sandwich_grad, starts, ks, cap_frac
    )
    m_bv, v_bv, solver_bv = solve_batch_mixture(
        lambda m: bias_val(m) + sandwich_obj(m),
        lambda m: bias_grad(m) + sandwich_grad(m), starts, ks, cap_frac
    )
    b_sw_rounded = counts_capped(m_sw, ks, n2, Acap)
    b_bv_rounded = counts_capped(m_bv, ks, n2, Acap)
    n_sw_rounded = {k: h[k] + b_sw_rounded[k] for k in ks}
    n_bv_rounded = {k: h[k] + b_bv_rounded[k] for k in ks}
    n_sw = dict(n_sw_rounded)
    n_bv = dict(n_bv_rounded)

    def disc_sw(n):
        return sandwich_obj(np.array([(n[k] - h[k]) / n2 for k in ks]))

    def disc_bv(n):
        m = np.array([(n[k] - h[k]) / n2 for k in ks]); return bias_val(m) + sandwich_obj(m)
    n_sw, ex_sw = exchange_improve(n_sw, h, Acap, ks, disc_sw, tol=1e-15, max_rounds=2000)
    n_bv, ex_bv = exchange_improve(n_bv, h, Acap, ks, disc_bv, tol=1e-15, max_rounds=2000)
    for label, counts in (
        ("closest-feasible", n_cf), ("opt-iw", n_opt),
        ("reference-opt-iw", n_ref), ("sandwich", n_sw), ("bias-variance", n_bv),
    ):
        validate_final_counts(counts, h, Acap, T_tot, ks, label)
        missing = [k for k in ks if q[k] > 0 and counts[k] <= 0]
        if missing:
            raise RuntimeError(f"{label}: positive-q sources lack final support: {missing}")
    b_sw = {k: n_sw[k] - h[k] for k in ks}; b_bv = {k: n_bv[k] - h[k] for k in ks}
    one_exchange_sw = best_one_exchange_delta(n_sw, h, Acap, ks, disc_sw)
    one_exchange_bv = best_one_exchange_delta(n_bv, h, Acap, ks, disc_bv)
    if one_exchange_sw < -1e-13 or one_exchange_bv < -1e-13:
        raise RuntimeError(
            f"integer one-exchange gate failed: sandwich={one_exchange_sw}, "
            f"biasvar={one_exchange_bv}"
        )

    def mixture_from_counts(counts):
        return np.asarray([(counts[k] - h[k]) / n2 for k in ks], dtype=float)

    def components(mixture):
        placement = float(bias_val(mixture))
        variance = float(sandwich_obj(mixture))
        return {"placement": placement, "variance": variance,
                "total": placement + variance}

    sw_components = {
        "continuous": components(np.asarray([m_sw[k] for k in ks], dtype=float)),
        "rounded": components(mixture_from_counts(n_sw_rounded)),
        "final": components(mixture_from_counts(n_sw)),
    }
    bv_components = {
        "continuous": components(np.asarray([m_bv[k] for k in ks], dtype=float)),
        "rounded": components(mixture_from_counts(n_bv_rounded)),
        "final": components(mixture_from_counts(n_bv)),
    }
    if not np.isclose(sw_components["continuous"]["variance"], v_sw, rtol=1e-11, atol=1e-14):
        raise RuntimeError("stored sandwich continuous objective mismatch")
    if not np.isclose(bv_components["continuous"]["total"], v_bv, rtol=1e-11, atol=1e-14):
        raise RuntimeError("stored bias-variance continuous objective mismatch")

    # New arms use fixed source-specific priority permutations.  Taking a
    # different prefix at another floor cannot perturb any other source.
    sel["q_total_cf"] = draw_by_source_priority(idx_by, b_cf, seed, "q_total_cf")
    sel["opt_iw_phase"] = draw_by_source_priority(idx_by, b_opt, seed, "opt_iw_phase")
    sel["opt_iw_plugin"] = sel["opt_iw_phase"]
    sel["opt_iw_ref"] = draw_by_source_priority(idx_by, b_ref, seed, "opt_iw_ref")
    sel["sandwich_a_u"] = draw_by_source_priority(idx_by, b_sw, seed, "sandwich_a_u")
    sel["biasvar_u"] = draw_by_source_priority(idx_by, b_bv, seed, "biasvar_u")
    sel["pool_iw_realized"] = sel["pool_prop"]
    if synthetic:
        # oracle: blocks of the generator (well specified, V = H at theta_true) on the candidate features
        th_true_r = U.T @ th_true
        p_c = expit(Zr_c @ th_true_r)
        Ho = {k: (Zr_c[src_c == k] * (p_c[src_c == k] * (1 - p_c[src_c == k]))[:, None]).T @ Zr_c[src_c == k] / max((src_c == k).sum(), 1) for k in ks}
        Hqo_raw = sum(q[k] * Ho[k] for k in ks)
        kernel_or, _ = ridge_iw_kernel(Hqo_raw, rho_fit)
        a_or = {k: float(np.sum(Ho[k] * kernel_or.T)) for k in ks}
        n_or, _ = greedy_counts({k: q[k] ** 2 * a_or[k] for k in ks}, h, Acap, T_tot, ks)
        sel["opt_iw_oracle"] = draw_by_source_priority(
            idx_by, {k: n_or[k] - h[k] for k in ks}, seed, "opt_iw_oracle"
        )

    def write_selection_artifact(directory):
        path = Path(directory) / f"sel_{target}_lam{lam:g}_s{seed}.npz"
        digest = savez_atomic(
            path,
            row_count=np.asarray(len(Z), dtype="<i8"),
            fit1=np.asarray(fit1, dtype="<i8"),
            candidate=np.asarray(cand, dtype="<i8"),
            test=np.asarray(test, dtype="<i8"),
            q_keys=np.asarray(ks, dtype=str),
            q_vals=np.asarray([q[k] for k in ks], dtype="<f8"),
            pid_fit1=np.asarray(pid[fit1]).astype(str),
            pid_candidate=np.asarray(pid[cand]).astype(str),
            pid_test=np.asarray(pid[test]).astype(str),
            **{f"arm_{a}": np.asarray(i, dtype="<i8") for a, i in sel.items()},
            **{f"pid_{a}": np.asarray(pid[np.asarray(i)]).astype(str) for a, i in sel.items()},
        )
        return path, digest

    source_modes = [source_fit_status[k]["mode"] for k in ks]
    design_arrays = {
        "schema_version": np.asarray(SCHEMA_VERSION),
        "source_keys": np.asarray(ks, dtype=str),
        "q": np.asarray([q[k] for k in ks], dtype="<f8"),
        "pi": np.asarray([pi[k] for k in ks], dtype="<f8"),
        "h": np.asarray([h[k] for k in ks], dtype="<i8"),
        "A": np.asarray([Acap[k] for k in ks], dtype="<i8"),
        "test_support": np.asarray([test_support[k] for k in ks], dtype="<i8"),
        "rho": np.asarray(rho_fit, dtype="<f8"),
        "C": np.asarray(C, dtype="<f8"),
        "N_fit": np.asarray(T_tot, dtype="<i8"),
        "n1": np.asarray(n1, dtype="<i8"),
        "n2": np.asarray(n2, dtype="<i8"),
        "H": np.stack([Hk[k] for k in ks]).astype("<f8"),
        "V": np.stack([Vk[k] for k in ks]).astype("<f8"),
        "Vpool": np.asarray(Vpool, dtype="<f8"),
        "theta_source_rho": np.stack([th_pk_common[k] for k in ks]).astype("<f8"),
        "G": np.stack([G_common[k] for k in ks]).astype("<f8"),
        "source_center_mode": np.asarray(source_modes, dtype=str),
        "Hq": np.asarray(Hq_raw, dtype="<f8"),
        "theta_q_rho": np.asarray(th_q_loc, dtype="<f8"),
        "a_hat": np.asarray([a_hat[k] for k in ks], dtype="<f8"),
        "a_tilde": np.asarray([a_til[k] for k in ks], dtype="<f8"),
        "a_pool": np.asarray(a_pool, dtype="<f8"),
        "H_ref": np.stack([Hk_r[k] for k in ks]).astype("<f8"),
        "V_ref": np.stack([Vk_r[k] for k in ks]).astype("<f8"),
        "Vpool_ref": np.asarray(Vpool_r, dtype="<f8"),
        "h_ref": np.asarray([h_r[k] for k in ks], dtype="<i8"),
        "Hq_ref": np.asarray(Hq_ref_raw, dtype="<f8"),
        "a_ref": np.asarray([a_ref[k] for k in ks], dtype="<f8"),
        "q_total_cf_n_final": np.asarray([n_cf[k] for k in ks], dtype="<i8"),
        "opt_iw_n_final": np.asarray([n_opt[k] for k in ks], dtype="<i8"),
        "sandwich_m_cont": np.asarray([m_sw[k] for k in ks], dtype="<f8"),
        "sandwich_n_cont": np.asarray([h[k] + n2 * m_sw[k] for k in ks], dtype="<f8"),
        "sandwich_n_rounded": np.asarray([n_sw_rounded[k] for k in ks], dtype="<i8"),
        "sandwich_n_final": np.asarray([n_sw[k] for k in ks], dtype="<i8"),
        "sandwich_gradient_cont": np.asarray(solver_sw["gradient"], dtype="<f8"),
        "sandwich_kkt_residual": np.asarray(solver_sw["kkt_residual_abs"], dtype="<f8"),
        "sandwich_one_exchange_best_delta": np.asarray(one_exchange_sw, dtype="<f8"),
        "biasvar_m_cont": np.asarray([m_bv[k] for k in ks], dtype="<f8"),
        "biasvar_n_cont": np.asarray([h[k] + n2 * m_bv[k] for k in ks], dtype="<f8"),
        "biasvar_n_rounded": np.asarray([n_bv_rounded[k] for k in ks], dtype="<i8"),
        "biasvar_n_final": np.asarray([n_bv[k] for k in ks], dtype="<i8"),
        "biasvar_gradient_cont": np.asarray(
            np.asarray(bias_grad(np.asarray([m_bv[k] for k in ks])))
            + np.asarray(sandwich_grad(np.asarray([m_bv[k] for k in ks]))),
            dtype="<f8",
        ),
        "biasvar_kkt_residual": np.asarray(solver_bv["kkt_residual_abs"], dtype="<f8"),
        "biasvar_one_exchange_best_delta": np.asarray(one_exchange_bv, dtype="<f8"),
        "gradient_gate_max_relative_error": np.asarray(gradient_gate_error, dtype="<f8"),
    }
    for prefix, stage_map, optimized in (
        ("sandwich", sw_components, "variance"),
        ("biasvar", bv_components, "total"),
    ):
        for stage, component_map in stage_map.items():
            suffix = "cont" if stage == "continuous" else stage
            for component, value in component_map.items():
                design_arrays[f"{prefix}_{component}_{suffix}"] = np.asarray(value, dtype="<f8")
            design_arrays[f"{prefix}_objective_{suffix}"] = np.asarray(
                component_map[optimized], dtype="<f8"
            )
    design_arrays.update({
        "sandwich_solver_json": json_scalar(solver_sw),
        "biasvar_solver_json": json_scalar(solver_bv),
        "pilot_fit_status_json": json_scalar(pilot_fit_status),
        "q_pilot_crossfit_status_json": json_scalar(crossfit_status),
        "common_fit_status_json": json_scalar(common_fit_status),
        "source_fit_status_json": json_scalar(source_fit_status),
        "reference_fit_status_json": json_scalar(reference_fit_status),
        "reference_source_fit_status_json": json_scalar(reference_source_fit_status),
    })
    design_array_manifest = array_manifest(design_arrays)

    if dump_dir is not None:
        write_selection_artifact(dump_dir)
        return {"seed": seed, "T": T, "target": target, "lam": lam, "dumped": True}

    selection_artifact = (None, None)
    basis_artifact = (None, None)
    design_artifact = (None, None)
    if artifact_dir is not None:
        artifact_dir = Path(artifact_dir)
        selection_artifact = write_selection_artifact(artifact_dir / "selections")
        basis_path = artifact_dir / "basis" / f"basis_{target}_lam{lam:g}_s{seed}.npz"
        basis_artifact = (basis_path, savez_atomic(basis_path, basis=np.asarray(U, dtype="<f8")))
        design_path = (artifact_dir / "design_state" /
                       f"design_{target}_lam{lam:g}_s{seed}.npz")
        design_artifact = (design_path, savez_atomic(design_path, **design_arrays))

    # ===================== fits and metrics =====================
    def evaluate(theta):
        acc_q = ll_q = wsum = 0.0; per = {}
        for k in ks:
            ti = test[src[test] == k]
            if len(ti) < E.MIN_SOURCE_TEST or q[k] <= 0:
                continue
            mm = Z[ti] @ theta
            a = float(np.mean((mm > 0) == (y[ti] > 0.5))); per[k] = a
            acc_q += q[k] * a; ll_q += q[k] * P._log_loss(theta, Z[ti], y[ti], 1.0); wsum += q[k]
        return acc_q / max(wsum, 1e-12), ll_q / max(wsum, 1e-12), per

    def counts_of(idx):
        s = src[idx]; return {k: int((s == k).sum()) for k in ks}

    out = {"seed": seed, "T": T, "target": target, "lam": lam, "C": float(C),
           "pi_target": pi.get(target), "m_star": {k: float(v) for k, v in m_star.items()},
           "m_ba": {k: float(v) for k, v in m_ba.items()}, "m_qtotal": {k: float(v) for k, v in mqt.items()},
           "m_ba_orc": {k: float(v) for k, v in m_bao.items()}, "arms": {},
           "design_state": {"n1_ks": n1, "n2": n2, "T_tot": T_tot, "h": h, "A": Acap,
                  "source_keys": list(ks), "test_support": test_support, "pi": pi, "q": q,
                  "row_index_hashes": {
                      "pilot_fit_sha256": selection_sha256(fit1),
                      "candidate_pool_sha256": selection_sha256(cand),
                      "test_sha256": selection_sha256(test),
                  },
                  "cand_total": int(len(cand)),
                  "feasibility": {"n_cf": n_cf,
                                  "q_continuously_feasible": q_continuous,
                                  "q_integer_exact": q_integer_exact,
                                  "l1": l1_cf, "lower_active": lo_act,
                                  "upper_active": hi_act, "Tq": {k: T_tot * q[k] for k in ks}},
                  "a_hat": a_hat, "a_tilde": a_til, "a_pool": a_pool, "a_ref": a_ref,
                  "hessian_floor_fraction": floor_frac,
                  "hessian_floor_fraction_ref": floor_frac_ref,
                  "hessian_floor_diagnostics": floor_diag,
                  "hessian_floor_diagnostics_ref": floor_diag_ref,
                  "spectrum_threshold_interpretation": "diagnostic only; the operational inverse uses the fitted ridge 1/(C*N_fit), not an eigenvalue floor",
                  "fit_ridge_strength": rho_fit,
                  "basis_sha256": array_sha256(U),
                  "basis_sidecar": (f"basis/{basis_artifact[0].name}" if basis_artifact[0] else None),
                  "basis_sidecar_sha256": basis_artifact[1],
                  "selection_sidecar": (f"selections/{selection_artifact[0].name}" if selection_artifact[0] else None),
                  "selection_sidecar_sha256": selection_artifact[1],
                  "design_state_sidecar": (f"design_state/{design_artifact[0].name}" if design_artifact[0] else None),
                  "design_state_sha256": design_artifact[1],
                  "design_state_arrays": design_array_manifest,
                  "effective_budget_opt": int(sum(n_opt[k] for k in ks if q[k] > 0)),
                  "opt_counts": n_opt, "opt_exchanges": moves_opt, "ref_counts": n_ref,
                  "sandwich": {"block_mode": "fixed cross-fitted pilot plug-in H_k and V_k",
                               "gradient_mode": "analytic frozen-block gradient; placement checked by central differences",
                               "risk_metric": "raw H_q; bread uses fitted rho=1/(C*N_fit); spectral threshold is diagnostic only",
                               "m_cont": {k: float(v) for k, v in m_sw.items()},
                               "n_cont": {k: float(h[k] + n2 * m_sw[k]) for k in ks},
                               "n_rounded": n_sw_rounded, "n_final": n_sw,
                               "objective": {stage: values["variance"] for stage, values in sw_components.items()},
                               "components": sw_components, "solver": solver_sw,
                               "exchanges": ex_sw, "one_exchange_best_delta": one_exchange_sw,
                               "cap_hit": [k for k in ks if n_sw[k] == h[k] + Acap[k]]},
                  "biasvar": {"m_cont": {k: float(v) for k, v in m_bv.items()},
                              "n_cont": {k: float(h[k] + n2 * m_bv[k]) for k in ks},
                              "n_rounded": n_bv_rounded, "n_final": n_bv,
                              "objective": {stage: values["total"] for stage, values in bv_components.items()},
                              "components": bv_components, "solver": solver_bv,
                              "exchanges": ex_bv, "one_exchange_best_delta": one_exchange_bv,
                              "cap_hit": [k for k in ks if n_bv[k] == h[k] + Acap[k]],
                              "pseudo_target_ridge": rho_fit,
                              "placement_expansion": "unpenalized q-risk about q-ridge target; includes -rho*theta_q^T delta",
                              "gradient_gate_max_relative_error": gradient_gate_error},
                  "fit_diagnostics": {"pilot": pilot_fit_status,
                                      "q_pilot_crossfit": crossfit_status,
                                      "common_ridge": common_fit_status,
                                      "source_common_ridge": source_fit_status,
                                      "reference": reference_fit_status,
                                      "reference_sources": reference_source_fit_status},
                  "theta_q_weighted_norm": float(np.linalg.norm(th_q_w)),
                  "pilot_weight_mass": float(w_pilot.sum()), "arms": {}}}
    for arm, idx in sel.items():
        idx = np.asarray(idx, dtype=int)
        if len(idx) != n2 or len(np.unique(idx)) != len(idx):
            raise RuntimeError(f"{arm}: selection length/uniqueness failure")
        if not np.isin(idx, cand).all():
            raise RuntimeError(f"{arm}: selected row outside candidate pool")
        if np.intersect1d(idx, fit1).size or np.intersect1d(idx, test).size:
            raise RuntimeError(f"{arm}: selection overlaps pilot or test")
        train = np.concatenate([fit1, idx])
        if len(train) != T_tot:
            raise RuntimeError(f"{arm}: final fit has {len(train)} rows, expected {T_tot}")
        s_tr = src[train]
        nb_all = counts_of(idx)
        nfin_all = {k: nb_all[k] + h[k] for k in ks}
        info = {
            "valid": True,
            "selection_sha256": selection_sha256(idx),
            "selected_rows": int(len(idx)),
            "counts_batch": nb_all,
            "counts_final": nfin_all,
            "r": {k: nfin_all[k] / T_tot for k in ks},
            "l1_r_q": float(sum(abs(nfin_all[k] / T_tot - q[k]) for k in ks)),
            "cap_hit": [k for k in ks if nb_all[k] >= Acap[k] and Acap[k] > 0],
            "weight_definition": "unweighted",
        }
        fit_status = None
        if arm in NEW_ARMS or arm == "opt_iw_oracle":
            info.update(selection_sha256=selection_sha256(idx),
                        selected_rows=int(len(idx)))
            if arm == "pool_iw_realized":
                info.update(selection_scheme="identical rows to legacy pool_prop")
            elif arm == "opt_iw_plugin":
                info.update(
                    selection_scheme="identical rows to opt_iw_phase",
                    source_priority_scheme="sha256-named RandomState permutation prefix v1",
                    source_priority_key="opt_iw_phase",
                )
            else:
                info.update(
                    selection_scheme="source-specific fixed priority prefix",
                    source_priority_scheme="sha256-named RandomState permutation prefix v1",
                    source_priority_key=arm,
                )
        if arm.startswith("pool_iw") and arm != "pool_iw_realized":
            wts = np.array([q.get(k, 0.0) / max(pi.get(k, 1e-12), 1e-12) for k in s_tr])
            if arm == "pool_iw_clip":
                wts = np.minimum(wts, 10.0)
            elif arm == "pool_iw_flat":
                wts = wts ** 0.5
            if arm != "pool_iw":
                wts = wts / max(wts.mean(), 1e-12)
            info["weight_definition"] = (
                "legacy q_k/pi_k source weights; not the corrected realized-frequency comparator"
            )
            info["weights"] = weight_stats(wts, T_tot)
            info["weights"]["mean_passed_to_fit"] = float(wts.mean())
            theta, fit_status = fit_w_status(Z[train], y[train], C, wts)
        elif arm in ("pool_iw_realized", "opt_iw_plugin", "opt_iw_ref", "opt_iw_phase", "opt_iw_oracle"):
            n_fin = counts_of(idx); n_fin = {k: n_fin[k] + h[k] for k in ks}     # final counts (pilot + batch)
            w_raw = None
            if arm == "opt_iw_phase":
                b_k = counts_of(idx)
                missing = [k for k in ks if q[k] > 0 and (h[k] == 0 or b_k[k] == 0)]
                if missing:
                    info.update(valid=False, reason=f"positive-q source missing from a phase: {missing}")
                else:
                    in_pilot = np.arange(len(train)) < len(fit1)
                    w_raw = np.zeros(len(train))
                    for i, k in enumerate(s_tr):
                        if k in q and q[k] > 0:
                            w_raw[i] = (q[k] / (h[k] / n1) if in_pilot[i]
                                        else q[k] / (b_k[k] / n2))
            else:
                w_raw = np.array([(q[k] / (n_fin[k] / T_tot)) if (k in q and q[k] > 0 and n_fin[k] > 0) else 0.0 for k in s_tr])
                for k in ks:                                   # gate: T^-1 sum_{i in k} w_i = q_k
                    if q[k] > 0:
                        assert abs(w_raw[s_tr == k].sum() / T_tot - q[k]) < 1e-9, "realized-weight identity violated"
            info["weight_definition"] = (
                "phase-specific q_k/(phase source frequency), globally mean-one normalized"
                if arm == "opt_iw_phase" else
                "final realized-frequency q_k/r_k, globally mean-one normalized"
            )
            if w_raw is not None:
                info["weights"] = weight_stats(w_raw, T_tot)
                wts = w_raw / max(w_raw.mean(), 1e-300)
                info["weights"]["mean_normalized"] = float(wts.mean())
            info["counts_final"] = n_fin; info["counts_batch"] = counts_of(idx)
            info["r"] = {k: n_fin[k] / T_tot for k in ks}
            info["l1_r_q"] = float(sum(abs(n_fin[k] / T_tot - q[k]) for k in ks))
            info["cap_hit"] = [k for k in ks if counts_of(idx)[k] >= Acap[k] and Acap[k] > 0]
            info["variance_trace_term_by_source"] = {
                k: (q[k] ** 2 * a_til[k] / n_fin[k]) if n_fin[k] > 0 else None
                for k in ks
            }
            info["deployment_excess_risk_contribution_by_source"] = {
                k: (0.5 * q[k] ** 2 * a_til[k] / n_fin[k]) if n_fin[k] > 0 else None
                for k in ks
            }
            info["fpc_variance_trace_term_by_source"] = {
                k: (q[k] ** 2 * a_til[k]
                    * (1.0 / n_fin[k] - 1.0 / (h[k] + Acap[k])))
                if n_fin[k] > 0 else None for k in ks
            }
            if info["valid"]:
                theta, fit_status = fit_w_status(Z[train], y[train], C, wts)
            else:
                theta = None
        else:
            theta, fit_status = fit_w_status(Z[train], y[train], C, None)
            if arm in NEW_ARMS:
                nb = counts_of(idx); n_fin = {k: nb[k] + h[k] for k in ks}
                info["counts_final"] = n_fin; info["counts_batch"] = nb
                info["r"] = {k: n_fin[k] / T_tot for k in ks}
                info["l1_r_q"] = float(sum(abs(n_fin[k] / T_tot - q[k]) for k in ks))
                info["cap_hit"] = [k for k in ks if nb[k] >= Acap[k] and Acap[k] > 0]
                if arm in ("sandwich_a_u", "biasvar_u"):
                    r_arm = {k: n_fin[k] / T_tot for k in ks}
                    _, inverse_arm, _ = sandwich_value(
                        r_arm, Hk, Vk, Hq_raw, ks, ridge=rho_fit
                    )
                    kernel_arm = inverse_arm @ Hq_raw @ inverse_arm
                    info["deployment_excess_risk_contribution_by_source"] = {
                        k: float(0.5 / T_tot * r_arm[k]
                                 * np.sum(Vk[k] * kernel_arm.T)) for k in ks
                    }
        if (arm in NEW_ARMS or arm == "opt_iw_oracle") and "counts_final" in info:
            n_common = info["counts_final"]
            missing_common_support = [k for k in ks if q[k] > 0 and n_common[k] <= 0]
            if missing_common_support:
                common_score = None
                common_kind = "undefined: positive-q source has zero final count"
                info["common_reference_design_score_reason"] = (
                    f"missing final support: {missing_common_support}"
                )
            elif arm in ("pool_iw_realized", "opt_iw_plugin", "opt_iw_ref",
                         "opt_iw_phase", "opt_iw_oracle"):
                common_score = 0.5 * sum(
                    q[k] ** 2 * a_ref_common[k] / n_common[k]
                    for k in ks if q[k] > 0
                )
                common_kind = "fixed reference source-IW variance"
            else:
                r_common = {k: n_common[k] / T_tot for k in ks}
                common_score = sandwich_value(
                    r_common, Hk_r, Vk_r, Hq_ref_raw, ks, ridge=rho_fit
                )[0] / (2.0 * T_tot)
                common_kind = "fixed reference unweighted sandwich variance"
            info["common_reference_design_score"] = (
                float(common_score) if common_score is not None else None
            )
            info["common_reference_design_score_kind"] = common_kind
            info["common_reference_fit_ridge"] = rho_fit
        selection_meta = {
            "selection_sha256": selection_sha256(idx),
            "selected_rows": int(len(idx)),
        }
        if theta is None:
            out["arms"][arm] = {"q_acc": None, "q_ll": None, "target_acc": None,
                                "n_target_labels": int((src[idx] == target).sum()),
                                **selection_meta}
        else:
            if arm in PRIMARY_FINAL_ARMS:
                require_fit_status(fit_status, f"primary final arm {arm}")
                if not np.isclose(float(fit_status["sample_weight_sum"]), T_tot,
                                  rtol=0.0, atol=1e-8):
                    raise RuntimeError(
                        f"{arm}: fitted weight mass {fit_status['sample_weight_sum']} != {T_tot}"
                    )
            fit_status.setdefault(
                "gradient_norm_per_weight",
                float(fit_status["gradient_norm"]) /
                max(float(fit_status["sample_weight_sum"]), 1.0),
            )
            fit_status.setdefault(
                "gradient_norm_per_weight_threshold", MAX_GRADIENT_NORM_PER_WEIGHT
            )
            acc_q, ll_q, per = evaluate(theta)
            coefficient_sha = array_sha256(theta)
            effective_ridge = 1.0 / (C * float(fit_status["sample_weight_sum"]))
            fit_record = {**fit_status, "coefficient_sha256": coefficient_sha,
                          "effective_ridge": effective_ridge}
            if artifact_dir is not None:
                model_path = (Path(artifact_dir) / "models" /
                              f"model_{target}_lam{lam:g}_s{seed}_{arm}.npz")
                model_file_sha = savez_atomic(
                    model_path,
                    coefficient=np.asarray(theta, dtype="<f8"),
                    converged=np.asarray(bool(fit_status["converged"])),
                    iterations=np.asarray(int(fit_status["iterations"]), dtype="<i8"),
                    hit_iteration_cap=np.asarray(bool(fit_status["hit_iteration_cap"])),
                    gradient_norm=np.asarray(float(fit_status["gradient_norm"]), dtype="<f8"),
                    gradient_norm_per_weight=np.asarray(
                        float(fit_record.get("gradient_norm_per_weight",
                                             fit_status["gradient_norm"] / max(
                                                 fit_status["sample_weight_sum"], 1.0))), dtype="<f8"),
                    gradient_norm_per_weight_threshold=np.asarray(
                        MAX_GRADIENT_NORM_PER_WEIGHT, dtype="<f8"),
                    sample_weight_sum=np.asarray(float(fit_status["sample_weight_sum"]), dtype="<f8"),
                    effective_ridge=np.asarray(effective_ridge, dtype="<f8"),
                    warnings_json=json_scalar(fit_status.get("warnings", [])),
                    optimizer_message=np.asarray(str(fit_status.get("optimizer_message", ""))),
                )
                fit_record.update(
                    model_sidecar=f"models/{model_path.name}",
                    model_sidecar_sha256=model_file_sha,
                )
            out["arms"][arm] = {"q_acc": acc_q, "q_ll": ll_q, "target_acc": per.get(target),
                                "n_target_labels": int((src[idx] == target).sum()), "n_train": int(len(train)),
                                "fit": fit_record, **selection_meta}
        out["design_state"]["arms"][arm] = info
    return out


# ----------------------------------------------------------------------------------------------
def summarise_allocation(rows):
    rows = [r for r in rows if r]
    out = {}
    for (tgt, lam) in sorted({(r["target"], r["lam"]) for r in rows}):
        sub = [r for r in rows if r["target"] == tgt and r["lam"] == lam]
        arms = [a for a in sub[0]["arms"]]
        cell = {"n_seeds": len(sub), "absolute": {}, "contrasts": {}}
        base_acc = np.array([r["arms"]["q_prop"]["q_acc"] for r in sub])
        base_ll = np.array([r["arms"]["q_prop"]["q_ll"] for r in sub])
        for a in arms:
            acc = np.array([r["arms"][a]["q_acc"] if r["arms"][a]["q_acc"] is not None else np.nan for r in sub])
            ll = np.array([r["arms"][a]["q_ll"] if r["arms"][a]["q_ll"] is not None else np.nan for r in sub])
            ok_acc = np.isfinite(acc) & np.isfinite(base_acc)
            ok_ll = np.isfinite(ll) & np.isfinite(base_ll)
            cell["absolute"][a] = {
                "q_acc": float(acc[ok_acc].mean()) if ok_acc.any() else None,
                "q_ll": float(ll[ok_ll].mean()) if ok_ll.any() else None,
                "n_valid": int((np.isfinite(acc) & np.isfinite(ll)).sum()),
                "acc_vs_qprop_pp": (paired_t_nullable(100 * (acc[ok_acc] - base_acc[ok_acc]))
                                     if ok_acc.sum() > 1 else None),
                "ll_vs_qprop": (paired_t_nullable(ll[ok_ll] - base_ll[ok_ll])
                                 if ok_ll.sum() > 1 else None),
            }
        for a, b in PRIMARY_CONTRASTS:
            if a not in arms or b not in arms:
                continue
            for metric, sign in (("q_ll", -1.0), ("q_acc", 100.0)):
                va = np.array([r["arms"][a][metric] if r["arms"][a][metric] is not None else np.nan for r in sub])
                vb = np.array([r["arms"][b][metric] if r["arms"][b][metric] is not None else np.nan for r in sub])
                ok = np.isfinite(va) & np.isfinite(vb)
                d = (va[ok] - vb[ok]) * (1.0 if metric == "q_ll" else 100.0)
                cell["contrasts"][f"{a}-{b}:{metric}"] = {
                    "mean": float(d.mean()) if len(d) else None, "n": int(len(d)),
                    "boot95": paired_boot_ci(d), "signflip_p": sign_flip_p(d),
                    "better_is": "lower" if metric == "q_ll" else "higher"}
        out[f"{tgt}@lam{lam}"] = cell
    return out


def summarise_target_averaged(rows, expected_targets=2, primary_lam=0.8):
    """Confirmatory contrasts after averaging targets within seed.

    A seed enters a contrast only if both target-specific measurements exist.
    At the pre-specified primary tilt, BH correction is applied jointly to the
    six tests (three method contrasts times two metrics) within this cell.
    Other tilts and target-wise tests from :func:`summarise_allocation` are diagnostic.
    """
    rows = [r for r in rows if r]
    targets = sorted({r["target"] for r in rows})
    if len(targets) != expected_targets:
        return {
            "analysis": "pre-specified target-averaged within-seed contrasts",
            "status": "not computed",
            "reason": f"requires exactly {expected_targets} targets; got {targets}",
            "targets": targets,
            "by_lambda": {},
        }
    by_lambda = {}
    family_entries = []
    for lam in sorted({r["lam"] for r in rows}):
        lookup = {(r["seed"], r["target"]): r for r in rows if r["lam"] == lam}
        complete = sorted({seed for seed, _ in lookup}
                          .intersection(*(set(seed for seed, target in lookup if target == t)
                                          for t in targets)))
        # The expression above begins with all seeds and intersects target
        # memberships.  Keep an explicit check as protection against an
        # accidental duplicate/missing row in a future writer.
        complete = [seed for seed in complete if all((seed, t) in lookup for t in targets)]
        cell = {"n_complete_seeds": len(complete), "targets": targets, "contrasts": {}}
        for a, b in PRIMARY_CONTRASTS:
            for metric in ("q_ll", "q_acc"):
                scale = 100.0 if metric == "q_acc" else 1.0
                d = []
                used = []
                for seed in complete:
                    per_target = []
                    valid = True
                    for target in targets:
                        ra = lookup[(seed, target)]["arms"].get(a, {}).get(metric)
                        rb = lookup[(seed, target)]["arms"].get(b, {}).get(metric)
                        if ra is None or rb is None or not np.isfinite(ra) or not np.isfinite(rb):
                            valid = False
                            break
                        per_target.append(scale * (ra - rb))
                    if valid:
                        d.append(float(np.mean(per_target)))
                        used.append(seed)
                d = np.asarray(d, float)
                key = f"{a}-{b}:{metric}"
                result = {
                    "mean": float(d.mean()) if len(d) else None,
                    "n": int(len(d)),
                    "seeds": used,
                    "boot95": paired_boot_ci(d),
                    "signflip_p_raw": sign_flip_p(d),
                    "contrast_definition": "mean over the two targets within seed; arm_a minus arm_b",
                    "better_is": "lower" if metric == "q_ll" else "higher",
                }
                cell["contrasts"][key] = result
                if np.isclose(lam, primary_lam):
                    family_entries.append((lam, key, metric, result))
                else:
                    result["multiplicity_status"] = "exploratory tilt; no BH adjustment"
        by_lambda[str(lam)] = cell

    # Keep the pre-specified family size even if an arm is invalid: an
    # unavailable test enters the multiplicity calculation as p=1 and is
    # separately visible through n=0/NaN, rather than shrinking the family.
    p_for_bh = [entry[3]["signflip_p_raw"] for entry in family_entries]
    adjusted = bh_adjust(p_for_bh)
    family_id = f"target-averaged_lambda-{primary_lam}_3-contrasts_x-2-metrics"
    for (_, _, _, result), p_bh in zip(family_entries, adjusted):
        result["signflip_p_bh"] = p_bh
        result["bh_reject_0.05"] = bool(np.isfinite(p_bh) and p_bh <= 0.05)
        result["bh_family"] = family_id
        result["multiplicity_status"] = "pre-specified six-test family"
    family = {
        "family_id": family_id,
        "primary_tilt": primary_lam,
        "n_hypotheses": len(family_entries),
        "complete_six_test_family": len(family_entries) == 2 * len(PRIMARY_CONTRASTS),
        "members": [f"lambda={lam}:{key}" for lam, key, _, _ in family_entries],
        "note": "three contrasts x two metrics; log loss primary, accuracy secondary",
    }
    return {
        "analysis": "pre-specified target-averaged within-seed contrasts",
        "status": "computed",
        "targets": targets,
        "family": family,
        "by_lambda": by_lambda,
    }


def _cref_for_seed(seed):
    Z, y, pid, src = _SHARED["Z"], _SHARED["y"], _SHARED["pid"], _SHARED["src"]
    return seed, E.select_C_ref(Z, y, pid, P.make_splits(pid, src, seed=seed).ref)


def _compare_record(rows, path):
    ref = json.load(open(path))
    key = {(r["seed"], r["target"], r["lam"]): r for r in ref["per_seed"] if r}
    worst = 0.0; n = 0
    for r in rows:
        if not r or (r["seed"], r["target"], r["lam"]) not in key:
            continue
        o = key[(r["seed"], r["target"], r["lam"])]
        for a in ARCHIVED_ARMS:
            if a in o["arms"] and a in r["arms"]:
                worst = max(worst, abs(o["arms"][a]["q_acc"] - r["arms"][a]["q_acc"])); n += 1
    return worst, n


def main() -> int:
    global EIG_FLOOR_REL, RIDGE_METRIC
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["shp_qwen"])
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--lambdas", nargs="+", type=float, default=None)
    ap.add_argument("--ba-init", default="q", choices=["q", "uniform"])
    ap.add_argument(
        "--spectrum-threshold-rel", "--eig-floor-rel",
        dest="spectrum_threshold_rel", type=float,
        default=DEFAULT_EIG_FLOOR_REL,
        help=("relative threshold for raw-spectrum diagnostics only; "
              "--eig-floor-rel is a deprecated compatibility spelling; "
              "the value never enters an operational inverse"),
    )
    ap.add_argument("--dump-selections", default=None)
    ap.add_argument("--artifact-root", default=None,
                    help="write immutable selection, basis, design-state, and fit-state sidecars under CELL/{selections,basis,design_state,models}")
    ap.add_argument("--verify-against-dumps", default=None, help="directory of archived selection dumps; assert equality")
    ap.add_argument("--compare-record", default=None, help="existing record; assert archived arms' accuracies match")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--ridge-metric", default="pairwise_acc", choices=["pairwise_acc", "log_loss"],
                    help="validation metric that selects the shared ridge penalty")
    args = ap.parse_args()
    if args.dump_selections is None and args.artifact_root is None:
        ap.error("--artifact-root is required for every scientific run")
    if args.targets is not None and len(args.cells) != 1:
        ap.error("--targets is allowed only with one --cells entry; multi-cell runs use TARGETS_BY_CELL")
    if not (0 < args.spectrum_threshold_rel < 1):
        ap.error("--spectrum-threshold-rel must lie strictly between 0 and 1")
    EIG_FLOOR_REL = args.spectrum_threshold_rel
    RIDGE_METRIC = args.ridge_metric
    lams = tuple(args.lambdas) if args.lambdas else E.LAMBDAS
    if len(set(lams)) != len(lams) or any(not np.isfinite(value) or value < 0 or value > 1 for value in lams):
        ap.error("--lambdas must be unique finite values in [0,1]")
    import multiprocessing as mp
    for name in args.cells:
        spec = E.CELLS[name]; t0 = time.time()
        print(f"\n=== ALLOC {name} T={args.T} ===", flush=True)
        Zo, _, pid, src = P.load_cell(spec["dataset"], spec["encoder"])
        from config import Config
        from data_loader import get_cache_path
        cfg = Config(); cfg.data.name = P.DATASET_NAMES[spec["dataset"]]; cfg.embedding.model_type = spec["encoder"]
        cache_path = get_cache_path(cfg.data, cfg.embedding)
        Z, y = P.orient(Zo, seed=E.SEED_BASE)
        probe = P.make_splits(pid, src, seed=E.SEED_BASE)
        counts = {k: (src[probe.acq_fit] == k).sum() for k in np.unique(src) if k != ""}
        eligible = [k for k, count in counts.items() if count > 1200]
        # The >1200 acq_fit-count rule is the default target-choice
        # heuristic, not a feasibility requirement.  A specified target
        # (TARGETS_BY_CELL or --targets) is validated by presence in acq_fit
        # with >= 50 rows there, the same floor as the per-seed candidate rule
        # the runs actually apply.  The hs_* targets multilingual/code
        # (925/1026 acq_fit rows) are feasible but fail the default heuristic.  When no target is specified the
        # default path still uses `eligible` unchanged.
        declared = tuple(args.targets) if args.targets is not None else TARGETS_BY_CELL.get(name, ())
        validation_pool = sorted(set(eligible) | {k for k in declared if counts.get(k, 0) >= 50})
        targets = resolve_targets(name, validation_pool, args.targets)
        print(f"    targets: {targets} (pool counts {[counts[t] for t in targets]})", flush=True)
        _SHARED.update(Z=Z, y=y, pid=pid, src=src)
        seeds = P.seed_schedule(args.seeds, E.SEED_BASE)
        with mp.get_context("fork").Pool(min(args.workers, len(seeds))) as pool:
            C_ref = dict(pool.map(_cref_for_seed, seeds))
        print(f"    C_ref per seed: {C_ref}", flush=True)
        jobs = [(t, l, s) for t in targets for l in lams for s in seeds]
        cell_artifact_dir = (Path(args.artifact_root) / name) if args.artifact_root else None
        rows = []
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = [pool.apply_async(run_seed_allocation, (None, None, None, None, args.T, t, l, s, C_ref, args.synthetic,
                                                  args.ba_init, args.dump_selections, args.verify_against_dumps,
                                                  cell_artifact_dir))
                   for t, l, s in jobs]
            for i, r in enumerate(res):
                rows.append(r.get())
                if (i + 1) % 20 == 0:
                    print(f"    {i+1}/{len(jobs)}", flush=True)
        if len(rows) != len(jobs) or any(row is None for row in rows):
            raise RuntimeError(
                f"incomplete allocation grid: received {sum(row is not None for row in rows)} "
                f"of {len(jobs)} required rows"
            )
        if args.verify_against_dumps:
            print(f"    archived arms verified against dumps in {args.verify_against_dumps} for {sum(1 for r in rows if r)} configurations", flush=True)
        if args.dump_selections:
            print(f"    dumped {sum(1 for r in rows if r)} selection files", flush=True)
            _SHARED.clear(); del Z, Zo; continue
        if args.compare_record:
            worst, n = _compare_record(rows, args.compare_record)
            print(f"    archived arms vs record {os.path.basename(args.compare_record)}: max |dq_acc| = {worst:.3g} over {n} entries", flush=True)
            assert worst < 1e-12, "archived arms do not reproduce the record"
        summ = summarise_allocation(rows)
        for key, c in summ.items():
            line = f"  {key:<26}"
            for a in ("q_prop", "q_total_cf", "pool_iw_realized", "opt_iw_phase", "opt_iw_plugin", "sandwich_a_u", "biasvar_u"):
                if a in c["absolute"]:
                    ll_value = c["absolute"][a]["q_ll"]
                    acc_value = c["absolute"][a]["q_acc"]
                    ll_text = f"{ll_value:.4f}" if ll_value is not None else "n/a"
                    acc_text = f"{100 * acc_value:.2f}" if acc_value is not None else "n/a"
                    line += f" {a}: ll {ll_text} acc {acc_text} |"
            print(line, flush=True)
            for k, v in c["contrasts"].items():
                # a contrast with too few valid seeds carries None
                # fields; the print must not crash the run before the record writes.
                m_txt = f"{v['mean']:+.4f}" if v.get("mean") is not None else "n/a"
                p_txt = f"{v['signflip_p']:.3g}" if v.get("signflip_p") is not None else "n/a"
                print(f"      {k}: mean {m_txt} CI {v.get('boot95')} p {p_txt}", flush=True)
        confirmatory = summarise_target_averaged(rows)
        summ["_target_average"] = confirmatory
        if confirmatory["status"] == "computed":
            print("  confirmatory target-averaged contrasts (raw/BH sign-flip p):", flush=True)
            for lam, c in confirmatory["by_lambda"].items():
                for key, value in c["contrasts"].items():
                    p_bh = value.get("signflip_p_bh")
                    p_bh_text = f"{p_bh:.3g}" if p_bh is not None else "n/a (exploratory tilt)"
                    m_txt = f"{value['mean']:+.4f}" if value.get("mean") is not None else "n/a"
                    p_txt = (f"{value['signflip_p_raw']:.3g}"
                             if value.get("signflip_p_raw") is not None else "n/a")
                    # n=0 confirmatory contrasts carry None; print must not crash
                    print(f"      lambda={lam} {key}: mean {m_txt} p={p_txt} p_BH={p_bh_text}", flush=True)
        else:
            print(f"  confirmatory analysis skipped: {confirmatory['reason']}", flush=True)
        rid = ("allocation_synthetic" if args.synthetic else "allocation")
        if args.ba_init != "q":
            rid += "init"
        if args.T != 4000:
            rid += f"t{args.T // 1000}k"
        if args.lambdas:
            rid += "lam"
        if not np.isclose(args.spectrum_threshold_rel, DEFAULT_EIG_FLOOR_REL):
            rid += "diag" + f"{args.spectrum_threshold_rel:.0e}".replace("-", "m")
        import sklearn, scipy
        manifest = {"schema_version": SCHEMA_VERSION, "code_commit": P._git_sha() if hasattr(P, "_git_sha") else None,
                    "script_sha256": _script_sha(),
                    "base_script_sha256": _sha(BASE_SCRIPTS / "exp_alloc_design.py"),
                    "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                                    "sklearn": sklearn.__version__},
                    "data": {"dataset": spec["dataset"], "encoder": spec["encoder"], "cache_file": os.path.basename(str(cache_path)),
                             "cache_sha256": _sha(cache_path) if os.path.exists(cache_path) else None},
                    "design": {"rank": E.RANK, "pilot_rule": "min(2000, ceil(0.33 T)), validation 25 percent of the pilot",
                               "minimum_source_test": int(E.MIN_SOURCE_TEST),
                               "ridge_grid": list(map(float, P.C_GRID)), "ridge_selection_metric": RIDGE_METRIC,
                               "spectrum_diagnostic_threshold_relative": EIG_FLOOR_REL,
                               "spectrum_diagnostics_version": "raw-spectrum-diagnostic-only",
                               "operational_inverse": "ridge coherent: H + rho_fit I; no eigenvalue floor",
                               "fit_ridge_strength": "per seed: rho_fit=1/(C*N_fit), matching sklearn lbfgs after mean-one IW normalization",
                               "placement_pseudo_target_ridge": "same per-seed rho_fit=1/(C*N_fit)",
                               "placement_metric": "second-order unpenalized q-risk about q-ridge target, including -rho theta_q^T delta",
                               "source_shrinkage": f"h/(h+{SHRINK_PRIOR}) below h={SHRINK_MIN_H}",
                               "source_center_stabilization": f"common-ridge source fit when h>={SHRINK_MIN_H}; pooled common-ridge fallback otherwise; every mode recorded",
                               "score_crossfit_folds": 2,
                               "crossfit_weight_normalization": "mean one independently within each fold; fold mass/ridge/status/hashes recorded",
                               "sandwich_blocks": "fixed cross-fitted pilot plug-in blocks; central-difference placement-gradient gate",
                               "continuous_solver": f"multistart SLSQP; simplex residual <= {SOLVER_FEAS_TOL}; KKT <= {SOLVER_KKT_ABS_TOL}+{SOLVER_KKT_REL_TOL}*maxabsgrad",
                               "integer_polish": "capped rounding followed by improving one-label exchanges; final one-exchange delta must be nonnegative within 1e-13",
                               "source_partition_gate": f"pilot and candidate rows completely covered; every positive-q source has pilot support and at least {E.MIN_SOURCE_TEST} test rows",
                               "reference_tuning_split": "prompt-disjoint random 75/25; source-balanced only in expectation",
                               "weights": "raw stored; normalized to mean one before the fit",
                               "final_fit_gradient_gate": f"gradient norm / fitted weight mass <= {MAX_GRADIENT_NORM_PER_WEIGHT}",
                               "artifact_contract": "immutable selection, basis, design-state, and final-model sidecars with full-file and shape/dtype-aware member SHA-256",
                               "confirmatory_family": "lambda=0.8; targets averaged within seed; plug-in Opt-IW versus Pool-IW and final-q, plus biasvar versus sandwich; two metrics; BH within cell; phase-IW diagnostic only"},
                    "rng": {"orientation": "RandomState(3100)", "splits": "RandomState(seed)", "pilot": "RandomState(seed), RandomState(seed+10000)",
                            "shared_arms": "RandomState(seed*613+7)", "bias_aware": "RandomState(seed*613+104729)",
                            "compensated": "RandomState(seed*613+224737)", "qhat": "RandomState(seed*613+424243)",
                            "crossfit_folds": "RandomState(seed+20000)",
                            "added_arms": "fixed SHA256-named per-(seed,arm,source) permutation prefixes"}}
        # The repository's legacy writer permits JavaScript-style NaN tokens.
        # Scientific records do not: unavailable statistics are explicit nulls
        # and any unexpected nonfinite quantity fails before publication.
        json.dumps({"rows": rows, "summary": summ, "manifest": manifest},
                   allow_nan=False, default=float)
        path = P.write_record(rid, {"tag": name, **spec, "T": args.T},
                              {"seeds": args.seeds, "lambdas": list(lams), "targets": targets, "rank": E.RANK,
                               "ba_init": args.ba_init, "C_ref": {str(k): v for k, v in C_ref.items()}, "cref_mode": "per_seed",
                               "synthetic": args.synthetic, "manifest": manifest},
                              [r for r in rows if r], summ, Path(__file__).name, t0,
                              out_dir=Path(args.out_dir) if args.out_dir else None)
        print(f"    wrote {path.name}  [{time.time()-t0:.0f}s]", flush=True)
        _SHARED.clear(); del Z, Zo
    return 0


if __name__ == "__main__":
    sys.exit(main())
