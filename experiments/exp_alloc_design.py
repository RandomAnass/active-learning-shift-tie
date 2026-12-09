"""Source allocation under deployment shift: Fisher-design arms and baselines.

The labelling pool has source mixture pi and deployment has mixture q = (1 - lam) pi + lam delta_target.
After a uniform pilot, each arm draws the remaining labels from the sources in a different proportion:
    pool_prop   proportional to pi
    q_prop      proportional to q
    design      A-optimal over sources, argmin_m tr(H_q (sum_k m_k I_k)^-1), from pilot Fisher matrices
    design_orc  the same with Fisher matrices at the reference fit (not deployable)
    margin      smallest |margin| over the whole pool
Metrics: q-weighted test accuracy and log loss.

Usage:
    python exp_alloc_design.py --cells shp_qwen uf_qwen --seeds 20 --workers 8
"""

from __future__ import annotations

import argparse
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

CELLS = {
    "shp_qwen": dict(dataset="shp", encoder="qwen"),
    "shp_mistral": dict(dataset="shp", encoder="mistral"),
    "uf_qwen": dict(dataset="uf", encoder="qwen"),
    "uf_mistral": dict(dataset="uf", encoder="mistral"),
    "hs_qwen": dict(dataset="helpsteer3", encoder="qwen"),
    "hs_mistral": dict(dataset="helpsteer3", encoder="mistral"),
    # objective-conflict dataset (HH-RLHF) and a third encoder
    "hh_qwen": dict(dataset="hh", encoder="qwen"),
    "hh_mistral": dict(dataset="hh", encoder="mistral"),
    "hh_llama": dict(dataset="hh", encoder="llama"),
    "shp_llama": dict(dataset="shp", encoder="llama"),
    "hs_llama": dict(dataset="helpsteer3", encoder="llama"),
}
SEED_BASE = 3100
RANK = 64                 # projection rank for the Fisher estimates
LAMBDAS = (0.5, 0.8, 1.0)
MIN_SOURCE_TEST = 150


def project_basis(Zp: np.ndarray, r: int) -> np.ndarray:
    """Rank-r basis of the pilot design via the Gram trick (n << d safe)."""
    G = Zp @ Zp.T
    mu, W = np.linalg.eigh(G)
    o = np.argsort(mu)[::-1][:r]
    U = Zp.T @ W[:, o]
    U /= np.maximum(np.linalg.norm(U, axis=0, keepdims=True), 1e-300)
    Q, _ = np.linalg.qr(U)
    return Q


def fisher_blocks(Zr, y, src, theta_r, ks, ridge=1e-4):
    """Per-source Fisher (I_k) and Hessian (H_k) on the projected space."""
    from scipy.special import expit
    out_I, out_H = {}, {}
    for k in ks:
        m = src == k
        Zk = Zr[m]
        w = expit(Zk @ theta_r)
        w = w * (1.0 - w)
        Ik = (Zk * w[:, None]).T @ Zk / max(m.sum(), 1)
        out_I[k] = Ik + ridge * np.eye(Zr.shape[1])
        out_H[k] = Ik            # matched local model: H_k = I_k at theta
    return out_I, out_H


def solve_allocation(I_ks: dict, H_q: np.ndarray, iters=250, lr=0.5):
    """Mirror descent for min_m tr(H_q (sum m_k I_k)^{-1}) on the simplex."""
    ks = list(I_ks)
    K = len(ks)
    m = np.ones(K) / K
    for _ in range(iters):
        M = sum(m[i] * I_ks[k] for i, k in enumerate(ks))
        Minv = np.linalg.inv(M)
        A = Minv @ H_q @ Minv
        # d/dm_k tr(H_q M^{-1}) = -tr(A I_k)
        g = np.array([-np.sum(A * I_ks[k]) for k in ks])
        m = m * np.exp(-lr * g / (np.abs(g).max() + 1e-30))
        m /= m.sum()
    val = float(np.sum(np.linalg.inv(sum(m[i] * I_ks[k] for i, k in enumerate(ks))) * H_q))
    return dict(zip(ks, m)), val


def fit_weighted(Z, y, C, w):
    """P.fit with per-row sample weights (importance weighting arm).
    Mirrors protocol.fit: ridge logistic, lbfgs, no intercept."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=P.LOGREG_MAX_ITER,
                             fit_intercept=False)
    clf.fit(Z, y, sample_weight=w)
    return clf.coef_.flatten()


def pseudo_true(m: dict, I_ks: dict, th_ks: dict, ks) -> np.ndarray:
    """theta(m) = (sum m_k I_k)^{-1} sum m_k I_k theta_k  (eq. (3))."""
    A = sum(m.get(k, 0.0) * I_ks[k] for k in ks)
    b = sum(m.get(k, 0.0) * I_ks[k] @ th_ks[k] for k in ks)
    return np.linalg.solve(A, b)


def solve_alloc_ba(I_ks, th_ks, H_q, q, pi_pilot, n1, n2,
                   iters=250, lr=0.5, init="q"):
    """Bias-aware allocation: minimise predicted local deployment risk

        Bias(m) + Var(m)
          = (th(m_eff) - th_q)' H_q (th(m_eff) - th_q)
            + tr( H_q [ (n1+n2) M(m_eff) ]^{-1} ),

    with m_eff = (n1 pi_pilot + n2 m)/(n1+n2) so the rule can correct the
    pilot's dilution of the phase-2 mixture, th_q the pseudo-true at the
    deployment mixture q, and every ingredient pilot-estimable (or reference-
    estimable in the oracle variant).  Mirror descent with the analytic
    gradient; theta(m) and M(m) from the same per-source blocks.
    """
    ks = list(I_ks)
    K = len(ks)
    th_q = pseudo_true(q, I_ks, th_ks, ks)
    c = n2 / (n1 + n2)
    if init == "uniform":
        m = np.ones(K) / K
    else:
        m = np.array([max(q.get(k, 0.0), 1e-12) for k in ks])
        m /= m.sum()
    for _ in range(iters):
        me = {k: (n1 * pi_pilot.get(k, 0.0) + n2 * m[i]) / (n1 + n2)
              for i, k in enumerate(ks)}
        A = sum(me[k] * I_ks[k] for k in ks)
        Ainv = np.linalg.inv(A)
        th = Ainv @ sum(me[k] * I_ks[k] @ th_ks[k] for k in ks)
        r = th - th_q
        Hr = H_q @ r
        B = Ainv @ H_q @ Ainv
        g = np.empty(K)
        for i, k in enumerate(ks):
            # dBias/dm_k = 2c (th - th_q)' H_q A^{-1} I_k (th_k - th)
            # dVar/dm_k  = -c tr(A^{-1} H_q A^{-1} I_k) / (n1+n2)
            g[i] = (2.0 * c * Hr @ (Ainv @ (I_ks[k] @ (th_ks[k] - th)))
                    - c * np.sum(B * I_ks[k]) / (n1 + n2))
        m = m * np.exp(-lr * g / (np.abs(g).max() + 1e-30))
        m /= m.sum()
    return dict(zip(ks, m))


def draw_by_alloc(idx_by_source, counts, rng):
    """Uniform draws inside each source at the given counts, shortfall respread."""
    got, short = [], 0
    for k, idx in idx_by_source.items():
        want = counts.get(k, 0)
        if want <= 0:
            continue
        if want >= len(idx):
            got.append(idx); short += want - len(idx)
        else:
            got.append(idx[rng.choice(len(idx), want, replace=False)])
    out = np.concatenate(got) if got else np.array([], int)
    if short > 0:
        pool = np.concatenate(list(idx_by_source.values()))
        spare = np.setdiff1d(pool, out, assume_unique=False)
        if len(spare):
            out = np.concatenate([out, spare[rng.choice(len(spare),
                                  min(short, len(spare)), replace=False)]])
    return out


def counts_from_frac(frac: dict, order, total):
    w = np.array([max(frac.get(k, 0.0), 0.0) for k in order]); w = w / w.sum()
    raw = w * total
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: total - base.sum()]:
        base[i] += 1
    return dict(zip(order, base.tolist()))


_SHARED = {}   # filled by main() before the fork so workers inherit Z copy-on-write instead of unpickling it per task


def _script_sha():
    import hashlib
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]


def select_C_ref(Z, y, pid, ref_idx):
    """Reference ridge: prompt-disjoint 75/25 cut INSIDE the given reference block,
    by a uniform random permutation of its prompts (balanced across sources in
    expectation; a positional cut would be source-skewed and share prompts at the seam).  Used per seed on that seed's own reference block,
    which is prompt-disjoint from that seed's test block (no test contact)."""
    ref_pids = pid[ref_idx]
    up = np.unique(ref_pids)
    up = up[np.random.RandomState(13).permutation(len(up))]
    infit = np.isin(ref_pids, up[:int(len(up) * 0.75)])
    C_ref, _ = P.select_C(Z, y, pid, ref_idx[infit], ref_idx[~infit],
                          score="pairwise_acc")
    return float(C_ref)


def _cref_for_seed(seed):
    Z, y, pid, src = _SHARED["Z"], _SHARED["y"], _SHARED["pid"], _SHARED["src"]
    return seed, select_C_ref(Z, y, pid, P.make_splits(pid, src, seed=seed).ref)


def run_seed(Z, y, pid, src, T, target, lam, seed, C_ref, synthetic=False,
             ba_init="q", dump_dir=None):
    if Z is None:
        Z, y, pid, src = _SHARED["Z"], _SHARED["y"], _SHARED["pid"], _SHARED["src"]
    splits = P.make_splits(pid, src, seed=seed)
    if isinstance(C_ref, dict):          # per-seed reference ridge (leakage-free)
        C_ref = C_ref[seed]
    if synthetic:
        # CONTROL: labels regenerated from one true theta (the reference fit)
        # on the SAME features.  Under correct specification the A-optimal rule
        # should beat q-proportional; on real labels it does not.  The gap
        # between the two runs isolates the misspecification-bias term.
        rng_s = np.random.RandomState(seed * 71 + 3)
        # random ref subsample: cache rows are grouped by source, so a head
        # slice is source-skewed (whole domains missing)
        rsub = splits.ref[np.random.RandomState(11).choice(
            len(splits.ref), min(20000, len(splits.ref)), replace=False)]
        th_true = P.fit(Z[rsub], y[rsub], C_ref)
        from scipy.special import expit
        y = (rng_s.rand(len(Z)) < expit(Z @ th_true)).astype(float)
    budget = P.make_budget(T)
    fit1, val = P.draw_pilot(splits, budget, seed=seed)
    C, _ = P.select_C(Z, y, pid, fit1, val, score="pairwise_acc")
    th_pilot = P.fit(Z[fit1], y[fit1], C)

    mask = np.zeros(len(Z), bool); mask[splits.acq_fit] = True; mask[fit1] = False
    cand = np.flatnonzero(mask)
    src_c = src[cand]
    ks = [k for k in np.unique(src_c) if (src_c == k).sum() >= 50 and k != ""]
    idx_by = {k: cand[src_c == k] for k in ks}
    pi = {k: len(idx_by[k]) / len(cand) for k in ks}
    if target not in ks:
        return None
    q = {k: (1 - lam) * pi[k] + lam * (1.0 if k == target else 0.0) for k in ks}

    # --- pilot-estimated design allocation --------------------------------
    U = project_basis(Z[fit1], RANK)
    Zr_p = Z[fit1] @ U
    th_r = U.T @ th_pilot
    # Fisher blocks measured on candidates (features known, no labels needed)
    Zr_c = Z[cand] @ U
    I_ks, H_ks = fisher_blocks(Zr_c, None, src_c, th_r, ks)
    H_q = sum(q[k] * H_ks[k] for k in ks)
    m_star, pred_design = solve_allocation(I_ks, H_q)

    # --- oracle-Fisher variant (reference model direction) ----------------
    ref = splits.ref
    rsub = ref[np.random.RandomState(11).choice(
        len(ref), min(20000, len(ref)), replace=False)]
    th_ref = P.fit(Z[rsub], y[rsub], C_ref)
    I_ko, H_ko = fisher_blocks(Zr_c, None, src_c, U.T @ th_ref, ks)
    H_qo = sum(q[k] * H_ko[k] for k in ks)
    m_orc, _ = solve_allocation(I_ko, H_qo)

    # --- bias-aware design (the constructive arm) -------------------------
    # Pilot mixture over ks, for the pilot-dilution correction in m_eff.
    src_p = src[fit1]
    n1 = int(np.isin(src_p, ks).sum())
    pi_p = {k: float((src_p == k).sum()) / max(n1, 1) for k in ks}
    n2_pre = min(budget.T_acq, len(cand))
    # Per-source preference fits.  Pilot version: own fit at >= 30 pilot
    # labels, else the pooled pilot fit (zero bias contribution).  Oracle
    # version: reference-block fit at >= 800 pairs (the prediction-test
    # threshold), else the pooled reference fit.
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
    m_ba = solve_alloc_ba(I_ks, th_pk, H_q, q, pi_p, n1, n2_pre, init=ba_init)
    m_bao = solve_alloc_ba(I_ko, th_ok, H_qo, q, pi_p, n1, n2_pre, init=ba_init)

    n2 = min(budget.T_acq, len(cand))
    rng = np.random.RandomState(seed * 613 + 7)
    margins = np.abs(Z[cand] @ th_pilot)
    # q-restricted margin: q-proportional quotas across sources, smallest
    # |margin| within each source.  If it matches q_prop, margin's harm under
    # shift is pure mixture displacement; if it lags, within-source margin
    # concentration also costs under shift.
    qcounts = counts_from_frac(q, ks, n2)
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
        "pool_prop": draw_by_alloc(idx_by, counts_from_frac(pi, ks, n2), rng),
        "q_prop": draw_by_alloc(idx_by, counts_from_frac(q, ks, n2), rng),
        "design": draw_by_alloc(idx_by, counts_from_frac(m_star, ks, n2), rng),
        "design_orc": draw_by_alloc(idx_by, counts_from_frac(m_orc, ks, n2), rng),
        "margin": cand[np.argsort(margins, kind="stable")[:n2]],
        "q_margin": qmargin,
    }
    # Bias-aware arms drawn from a DEDICATED stream so every arm above
    # reproduces the earlier records bit-for-bit (the shared stream `rng` is
    # consumed in the exact order of the dict literal above, unchanged).
    rng_ba = np.random.RandomState(seed * 613 + 104729)
    sel["design_ba"] = draw_by_alloc(idx_by, counts_from_frac(m_ba, ks, n2), rng_ba)
    sel["design_ba_orc"] = draw_by_alloc(idx_by, counts_from_frac(m_bao, ks, n2), rng_ba)
    # Importance-weighting baseline: SAME labels as pool-proportional (no new
    # draws, so every arm above is untouched); the fit reweights each row by
    # q_k/pi_k, testing "label once at pool proportions, reweight per
    # deployment" against spending the budget at deployment proportions.
    sel["pool_iw"] = sel["pool_prop"]
    # Compensated q-proportional: choose phase-two m so the TOTAL mixture
    # (n1*pi_p + n2*m)/(n1+n2) equals q exactly where feasible (negative
    # components clipped to the simplex).  Dedicated stream: additive arm.
    mqt = {k: max(((n1 + n2_pre) * q[k] - n1 * pi_p.get(k, 0.0)) / n2_pre, 0.0)
           for k in ks}
    tqt = sum(mqt.values())
    mqt = {k: v / max(tqt, 1e-12) for k, v in mqt.items()}
    rng_qt = np.random.RandomState(seed * 613 + 224737)
    sel["q_total"] = draw_by_alloc(idx_by, counts_from_frac(mqt, ks, n2), rng_qt)
    # Fairer reweighting variants: SAME pool-proportional
    # labels, different weight treatment at fit time (no new draws, so every
    # arm above is untouched).
    sel["pool_iw_sn"] = sel["pool_prop"]
    sel["pool_iw_clip"] = sel["pool_prop"]
    sel["pool_iw_flat"] = sel["pool_prop"]
    # q-hat misestimation arms: passive sampling at a perturbed deployment
    # estimate qhat = (1-eps) q + eps pi, evaluated against the true q.
    # Dedicated stream: every arm above reproduces the prior records exactly.
    rng_qh = np.random.RandomState(seed * 613 + 424243)
    for eps, aname in ((0.1, "qhat10"), (0.3, "qhat30")):
        qh = {k: (1 - eps) * q.get(k, 0.0) + eps * pi.get(k, 0.0) for k in ks}
        sel[aname] = draw_by_alloc(idx_by, counts_from_frac(qh, ks, n2), rng_qh)

    test = splits.test
    if dump_dir is not None:
        keep_pids = pid
        np.savez_compressed(
            os.path.join(dump_dir, f"sel_{target}_lam{lam}_s{seed}.npz"),
            fit1=fit1, test=test,
            q_keys=np.array(ks), q_vals=np.array([q[k] for k in ks]),
            pid_fit1=keep_pids[fit1],
            **{f"arm_{a}": np.asarray(i) for a, i in sel.items()},
            **{f"pid_{a}": keep_pids[np.asarray(i)] for a, i in sel.items()})
        return {"seed": seed, "T": T, "target": target, "lam": lam,
                "dumped": True}
    out = {"seed": seed, "T": T, "target": target, "lam": lam, "C": float(C),
           "pi_target": pi.get(target), "m_star": {k: float(v) for k, v in m_star.items()},
           "m_ba": {k: float(v) for k, v in m_ba.items()},
           "m_qtotal": {k: float(v) for k, v in mqt.items()},
           "m_ba_orc": {k: float(v) for k, v in m_bao.items()},
           "arms": {}}
    for arm, idx in sel.items():
        train = np.concatenate([fit1, idx])
        if arm.startswith("pool_iw"):
            wts = np.array([q.get(k, 0.0) / max(pi.get(k, 1e-12), 1e-12)
                            for k in src[train]])
            if arm == "pool_iw_clip":
                wts = np.minimum(wts, 10.0)
            elif arm == "pool_iw_flat":
                wts = wts ** 0.5
            if arm != "pool_iw":
                wts = wts / max(wts.mean(), 1e-12)   # self-normalized
            theta = fit_weighted(Z[train], y[train], C, wts)
        else:
            theta = P.fit(Z[train], y[train], C)
        acc_q = ll_q = wsum = 0.0
        per = {}
        for k in ks:
            ti = test[src[test] == k]
            if len(ti) < MIN_SOURCE_TEST or q[k] <= 0:
                continue
            mm = Z[ti] @ theta
            a = float(np.mean((mm > 0) == (y[ti] > 0.5)))
            per[k] = a
            acc_q += q[k] * a
            ll_q += q[k] * P._log_loss(theta, Z[ti], y[ti], 1.0)
            wsum += q[k]
        out["arms"][arm] = {"q_acc": acc_q / max(wsum, 1e-12),
                            "q_ll": ll_q / max(wsum, 1e-12),
                            "target_acc": per.get(target),
                            "n_target_labels": int((src[idx] == target).sum())}
    return out


def summarise(rows):
    rows = [r for r in rows if r]
    out = {}
    for (tgt, lam) in sorted({(r["target"], r["lam"]) for r in rows}):
        sub = [r for r in rows if r["target"] == tgt and r["lam"] == lam]
        cell = {}
        base = np.array([r["arms"]["q_prop"]["q_acc"] for r in sub])
        for arm in ("pool_prop", "q_prop", "design", "design_orc", "margin",
                    "q_margin", "design_ba", "design_ba_orc", "pool_iw",
                    "q_total", "pool_iw_sn", "pool_iw_clip", "pool_iw_flat",
                    "qhat10", "qhat30"):
            if arm not in sub[0]["arms"]:
                continue
            a = np.array([r["arms"][arm]["q_acc"] for r in sub])
            d = a - base
            cell[arm] = {"q_acc": float(a.mean()),
                         "vs_qprop_pp": P.paired_t(d),
                         "target_labels": float(np.mean(
                             [r["arms"][arm]["n_target_labels"] for r in sub]))}
        cell["n_seeds"] = len(sub)
        cell["pi_target"] = float(np.mean([r["pi_target"] for r in sub]))
        out[f"{tgt}@lam{lam}"] = cell
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["shp_qwen"])
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--targets", nargs="+", default=None,
                    help="source names; default = one minority + one mid source")
    ap.add_argument("--synthetic", action="store_true",
                    help="regenerate labels from one true theta (control run)")
    ap.add_argument("--lambdas", nargs="+", type=float, default=None,
                    help="deployment tilts (default: module LAMBDAS)")
    ap.add_argument("--ba-init", default="q", choices=["q", "uniform"],
                    help="bias-aware solver initialisation (robustness runs)")
    ap.add_argument("--cref-mode", default="per_seed", choices=["per_seed", "cell"],
                    help="reference ridge: per_seed = selected on each seed's own "
                         "reference block (default, no test contact); cell = the "
                         "original rule (one value from the seed-3100 block)")
    ap.add_argument("--rid-suffix", default="",
                    help="suffix appended to the record id (e.g. 'r' for the rerun generation)")
    ap.add_argument("--dump-selections", default=None,
                    help="directory: write per-config selected indices and stop")
    args = ap.parse_args()
    lams = tuple(args.lambdas) if args.lambdas else LAMBDAS

    for name in args.cells:
        spec = CELLS[name]
        t0 = time.time()
        print(f"\n=== ALLOC {name} T={args.T} ===", flush=True)
        Zo, _, pid, src = P.load_cell(spec["dataset"], spec["encoder"])
        Z, y = P.orient(Zo, seed=SEED_BASE)
        probe = P.make_splits(pid, src, seed=SEED_BASE)
        counts = {k: (src[probe.acq_fit] == k).sum()
                  for k in np.unique(src) if k != ""}
        big = sorted(counts, key=counts.get, reverse=True)
        eligible = [k for k in big if counts[k] > 1200]
        targets = args.targets or [eligible[-1], eligible[len(eligible) // 2]]
        print(f"    targets: {targets} (pool counts {[counts[t] for t in targets]})",
              flush=True)

        # C_ref split: prompt-disjoint and source-balanced (a positional cut
        # of the ref block is source-skewed and shares prompts at the seam)
        import multiprocessing as mp
        _SHARED.update(Z=Z, y=y, pid=pid, src=src)      # shared through fork; same computation, no per-task pickling
        seeds = P.seed_schedule(args.seeds, SEED_BASE)
        if args.cref_mode == "cell":
            C_ref = select_C_ref(Z, y, pid, probe.ref)
            print(f"    C_ref (cell rule, seed-3100 block): {C_ref}", flush=True)
        else:
            with mp.get_context("fork").Pool(min(args.workers, len(seeds))) as pool:
                C_ref = dict(pool.map(_cref_for_seed, seeds))
            print(f"    C_ref per seed: {C_ref}", flush=True)

        jobs = [(t, l, s) for t in targets for l in lams for s in seeds]
        rows = []
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = [pool.apply_async(run_seed, (None, None, None, None, args.T, t, l, s,
                                               C_ref, args.synthetic,
                                               args.ba_init,
                                               args.dump_selections))
                   for t, l, s in jobs]
            for i, r in enumerate(res):
                rows.append(r.get())
                if (i + 1) % 20 == 0:
                    print(f"    {i+1}/{len(jobs)}", flush=True)

        if args.dump_selections:
            print(f"    dumped {sum(1 for r in rows if r)} selection files to "
                  f"{args.dump_selections}", flush=True)
            del Z, Zo
            continue
        summ = summarise(rows)
        for key, c in summ.items():
            d, o, m, p = (c[a]["vs_qprop_pp"] for a in
                          ("design", "design_orc", "margin", "pool_prop"))
            qm = c["q_margin"]["vs_qprop_pp"]
            ba = c["design_ba"]["vs_qprop_pp"]
            bo = c["design_ba_orc"]["vs_qprop_pp"]
            print(f"  {key:<28} q_acc qprop {c['q_prop']['q_acc']:.4f} | "
                  f"design {100*d['mean']:+.2f}pp (p={d['p']:.3g}) | "
                  f"oracle {100*o['mean']:+.2f} | margin {100*m['mean']:+.2f} | "
                  f"qmargin {100*qm['mean']:+.2f} (p={qm['p']:.3g}) | "
                  f"pool {100*p['mean']:+.2f} | "
                  f"BA {100*ba['mean']:+.2f} (p={ba['p']:.3g}) | "
                  f"BAorc {100*bo['mean']:+.2f} (p={bo['p']:.3g})", flush=True)

        rid = ("allocation_design_synthetic" if args.synthetic else "allocation_design") + args.rid_suffix
        if args.ba_init != "q":
            rid += "init"
        if args.T != 4000:
            rid += f"t{args.T // 1000}k"
        if args.lambdas:
            rid += "lam"
        path = P.write_record(rid, {"tag": name, **spec, "T": args.T},
                              {"seeds": args.seeds, "lambdas": list(lams),
                               "targets": targets, "rank": RANK,
                               "ba_init": args.ba_init,
                               "C_ref": (float(C_ref) if not isinstance(C_ref, dict)
                                         else {str(k): v for k, v in C_ref.items()}),
                               "cref_mode": args.cref_mode,
                               "script_sha256": _script_sha()},
                              [r for r in rows if r], summ,
                              "exp_alloc_design.py", t0)
        print(f"    wrote {path.name}  [{time.time()-t0:.0f}s]", flush=True)
        _SHARED.clear()
        del Z, Zo
    return 0


if __name__ == "__main__":
    sys.exit(main())
