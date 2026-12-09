#!/usr/bin/env python
"""Summed Rao-Kupper Fisher information of the selected tie batches, with nu known or estimated.

Replays the recorded UltraFeedback truthfulness runs of run_uf_ties.py and computes, per batch, the summed
information about the margin and its Schur complement after estimating nu. Outputs: results/robustness/tieschur/.

Usage:
    python schur_diagnostic.py --settings adapted ultrachat ultrachat_mean --jobs 8
"""

# Estimator statement stored in every output record.
ESTIMATOR_STATEMENT = """For each realized batch B, with reference parameter theta_ref = the
  history block's calibrated ll-selector fit (temperature-scaled, i.e.
  s_hist * theta_hist as returned by fit_calibrated) and nu_ref = nu_hist,
  and V = the top-`rank` eigenvectors of the uncentered history second-moment
  matrix sum_h z_h z_h^T (the common rank-64 support), define
  v_i = V^T z_i and xi_i = z_i^T theta_ref. The summed joint blocks are
    I_tt = sum_{i in B} lambda_nu(xi_i) v_i v_i^T,
    I_tk = sum_{i in B} gamma_nu(xi_i) v_i,
    I_kk = sum_{i in B} tau_nu(xi_i),
  with the paper's closed forms (App. C, Eq. 88 and Lemma 1; t = e^xi,
  u = t + 1/t, A = nu*u + 1 + nu^2):
    lambda_nu(xi) = nu^2 (nu u + 2) / A^2,
    gamma_nu(xi)  = - nu^3 (t - 1/t) / A^2,
    tau_nu(xi)    = nu^2 [nu(nu^2+3)u + 2(3nu^2+1)] / ((nu^2-1) A^2).
  The efficient information is the Schur complement of the SUMMED blocks
  (paper Eq. 11 / Eq. 96: sum first, then eliminate kappa):
    I_eff(J) = I_tt - I_tk I_tk^T / (I_kk + J),
  reported at J = 0 (batch-only) and J = J_hist, where J_hist =
  sum over history rows of tau_nu(xi_h) at the same reference (the paper's
  prior-information term; history rows are treated as carrying kappa
  information but no theta-kappa cross-information, as in Eq. 91).
  The fixed-nu comparison is I_tt alone. NO importance weighting enters
  anywhere: every realized comparison contributes with weight one; this is a
  diagnostic of acquired batch geometry, not an estimator of deployment risk.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_arena55k_ties as A   # shared protocol helpers (fit_calibrated, evaluate, const_logloss, xi_star)
import run_uf_ties as U         # margins, band, band_diag, j_crit; the replayed selection logic

# The two primary tie records (adapted mean-pooled run; ultrachat last-token
# source-restricted run), plus the mean-pooled ultrachat record that Appendix
# D.7's printed numbers (nu_hat = 5.33, J = 0.32, Jcrit = 0.70, zero 65.77)
# come from; choose with --settings.
RECORDS = {
    "adapted":        "results/uf_truthfulness_adapted_mean.json",
    "ultrachat":      "results/uf_truthfulness_source_ultrachat_adapted_last.json",
    "ultrachat_mean": "results/uf_truthfulness_source_ultrachat_adapted_mean.json",
}

XI_CLIP = 350.0        # |xi| beyond this: weights are < e^-350, evaluate at the clip to avoid overflow
PEAK_ARMS = ("hist_peak", "pilot_peak", "off6")

# ---------------------------------------------------------------- closed forms

def _u_form(xi, nu):
    xi = np.clip(np.asarray(xi, np.float64), -XI_CLIP, XI_CLIP)
    t = np.exp(xi)
    u = t + 1.0 / t
    Aq = nu * u + 1.0 + nu * nu
    return t, u, Aq


def lam_nu(xi, nu):
    """Scalar Fisher information for xi, nu fixed (paper Lemma 1, Eq. 9)."""
    _, u, Aq = _u_form(xi, nu)
    return nu * nu * (nu * u + 2.0) / (Aq * Aq)


def gam_nu(xi, nu):
    """theta-kappa cross-information gamma_nu (paper Eq. 88), kappa = log nu."""
    t, _, Aq = _u_form(xi, nu)
    return -(nu ** 3) * (t - 1.0 / t) / (Aq * Aq)


def tau_nu_closed(xi, nu):
    """kappa-kappa information tau_nu (paper Eq. 88)."""
    _, u, Aq = _u_form(xi, nu)
    B = nu * (nu * nu + 3.0) * u + 2.0 * (3.0 * nu * nu + 1.0)
    return nu * nu * B / ((nu * nu - 1.0) * Aq * Aq)


def lam_nu_J(xi, nu, J):
    """Interpolated efficient information lambda_{nu,J} (paper Eq. 91)."""
    return lam_nu(xi, nu) - gam_nu(xi, nu) ** 2 / (tau_nu_closed(xi, nu) + J)


# ------------------------------------------------------------- batch machinery

def fisher_blocks(z_supp, xi, nu):
    """Summed joint Fisher blocks over a batch on the support coordinates."""
    lam = lam_nu(xi, nu); gam = gam_nu(xi, nu); tau = tau_nu_closed(xi, nu)
    z64 = np.asarray(z_supp, np.float64)
    Itt = (z64 * lam[:, None]).T @ z64
    Itk = (z64 * gam[:, None]).sum(0)
    Ikk = float(tau.sum())
    return Itt, Itk, Ikk


def schur_eff(Itt, Itk, Ikk, J=0.0):
    """Efficient information: Schur complement of the summed blocks (Eq. 11/96)."""
    return Itt - np.outer(Itk, Itk) / (Ikk + J)


def spectrum_summary(M):
    ev = np.linalg.eigvalsh((M + M.T) / 2.0)
    return {"trace": float(np.trace(M)), "min_eig": float(ev[0]),
            "eigs_bottom3": [float(v) for v in ev[:3]],
            "eigs_top3": [float(v) for v in ev[-3:]]}


def perp_spectrum(Itt, Itk):
    """Spectrum of I_tt restricted to the complement of u = I_tk/||I_tk||."""
    nrm = float(np.linalg.norm(Itk))
    d = len(Itk)
    if nrm == 0.0:
        return None, nrm
    Q, _ = np.linalg.qr(np.column_stack([Itk / nrm, np.eye(d)[:, :d - 1]]))
    Bc = Q[:, 1:]                       # orthonormal complement of u (d x d-1)
    ev = np.linalg.eigvalsh(Bc.T @ Itt @ Bc)
    return ev, nrm


def batch_criteria(z_supp, xi_ref, nu_ref, J_hist):
    Itt, Itk, Ikk = fisher_blocks(z_supp, xi_ref, nu_ref)
    ev_perp, itk_norm = perp_spectrum(Itt, Itk)
    u = Itk / itk_norm if itk_norm > 0 else np.zeros_like(Itk)
    along = float(u @ Itt @ u)
    out = {"n": int(len(xi_ref)), "I_kk": Ikk, "Itk_norm": itk_norm,
           "fixed_nu": spectrum_summary(Itt),
           "schur_batch_only": spectrum_summary(schur_eff(Itt, Itk, Ikk, 0.0)),
           "schur_with_hist": spectrum_summary(schur_eff(Itt, Itk, Ikk, J_hist))}
    for tag, J in (("batch_only", 0.0), ("with_hist", J_hist)):
        c = itk_norm ** 2 / (Ikk + J)
        out[f"correction_{tag}"] = {
            "c_rank1": float(c),                        # eigen-scale of the removed rank-one term
            "info_along_removed_dir": along,            # u^T I_tt u
            "frac_removed_along_dir": float(c / along) if along > 0 else None,
            "c_over_trace": float(c / np.trace(Itt)),
            "perp_min": float(ev_perp[0]) if ev_perp is not None else None,
            "perp_median": float(np.median(ev_perp)) if ev_perp is not None else None,
            "c_over_perp_min": float(c / ev_perp[0]) if ev_perp is not None and ev_perp[0] > 0 else None,
            "c_over_perp_median": float(c / np.median(ev_perp)) if ev_perp is not None else None}
    return out


# ------------------------------------------------------------------- data load

def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_data(prot, feats, meta_path, axis):
    """Byte-faithful copy of the data pipeline of run_uf_ties.main,
    parameterized by the record's stored protocol block."""
    zm = np.load(feats, mmap_mode="r")
    meta = np.load(meta_path, allow_pickle=True)
    aspects = list(meta["aspects"]); ax = aspects.index(axis)
    lab = meta["labels"][:, ax].astype(int); pid = meta["prompt_ids"].astype(int); flag = meta["flag"]
    norms = np.empty(len(zm), np.float32)
    for a in range(0, len(zm), 50_000):
        blk = np.asarray(zm[a:a + 50_000]); norms[a:a + 50_000] = np.linalg.norm(blk, axis=1)
    finite = np.isfinite(norms)
    med = float(np.median(norms[finite & (norms > 0)]))
    tiny_thr = 0.01 * med if prot["degenerate_rule"] == "relative" else 1e-6
    tiny_all = finite & (norms <= tiny_thr)
    keep = (lab != 9) & finite & ~tiny_all
    if prot.get("source"):
        keep &= meta["source"].astype(str) == prot["source"]
    if prot.get("max_prompts"):
        keep &= pid < prot["max_prompts"]
    idx_keep = np.where(keep)[0]
    z = np.ascontiguousarray(zm[idx_keep]); del zm
    y = lab[idx_keep].copy(); ph = pid[idx_keep].astype(str)
    flip = np.random.RandomState(A.SPLIT_SEED + 7).rand(len(z)) < 0.5
    z[flip] *= -1; y[flip] *= -1
    tiny = norms[idx_keep] <= 0.01 * med
    groups = np.unique(ph)
    if prot.get("split_file"):
        sf = np.load(prot["split_file"], allow_pickle=True)
        smap = {str(int(p_)): str(s_) for p_, s_ in zip(sf["pid"], sf["part"])}
        part = np.array([smap.get(g, "drop") for g in ph])
    else:
        gperm = np.random.RandomState(A.SPLIT_SEED).permutation(len(groups))
        n_h, n_p = int(0.3 * len(groups)), int(0.5 * len(groups))
        gset = {g: ("hist" if i < n_h else "pool" if i < n_h + n_p else "test")
                for i, g in enumerate(groups[gperm])}
        part = np.array([gset[g] for g in ph])
    hist, pool, test = (np.where(part == s)[0] for s in ("hist", "pool", "test"))
    if prot.get("hist_exclude_file"):
        ex_ = np.load(prot["hist_exclude_file"]).astype(int).astype(str)
        hist = hist[~np.isin(ph[hist], ex_)]
    if prot.get("hist_max_prompts"):
        hp = np.unique(ph[hist])
        hp = hp[np.random.RandomState(A.SPLIT_SEED + 1).permutation(len(hp))[:prot["hist_max_prompts"]]]
        hist = hist[np.isin(ph[hist], hp)]
    counts = {"kept": int(len(z)), "hist": int(len(hist)), "pool": int(len(pool)),
              "test": int(len(test)), "tie_fraction": float((y == 0).mean()),
              "reconstructed_fraction": float((flag[idx_keep] == 2).mean())}
    return z, y, ph, tiny, hist, pool, test, counts, med


# ---------------------------------------------------------------- cell replay

def replay_cell(T, seed, z, y, ph, tiny, pool, nu_hist, th_hist, V, J_hist,
                model, rec_row, arms_wanted, tau_hist_ref_nu):
    """Deterministic replay of run_uf_ties.run_cell's 'll'-selector
    selection (no refits: only the pilot calibration that defines the bands),
    verification against the record's batch summaries, and the Schur criteria."""
    n_pilot = min(2000, T // 3); n_batch = T - n_pilot
    rng = np.random.RandomState(1000 + seed)
    pilot = rng.choice(pool, n_pilot, replace=False)
    rest = np.setdiff1d(pool, pilot)
    uniform_idx = rng.choice(rest, n_batch, replace=False)
    run_rec = rec_row["runs"]["ll"]
    if "same_as" in run_rec:                       # 'll' is never an alias, but keep the guard
        run_rec = rec_row["runs"][run_rec["same_as"]]
    C = float(run_rec["C"])
    th_p, nu_p, s_p, cap_p = A.fit_calibrated(z[pilot], y[pilot], ph[pilot], C, seed, model)
    xi_abs = np.abs(U.margins(z, rest, th_p))
    centers = {"zero_band": 0.0, "off6": A.xi_star(U.NU_OFF),
               "hist_peak": A.xi_star(nu_hist) if nu_hist > 3 else None,
               "pilot_peak": A.xi_star(nu_p) if nu_p > 3 else None}
    sel_idx = {"uniform": uniform_idx, "zero_band": rest[np.argsort(xi_abs)[:n_batch]],
               "off6": U.band(rest, xi_abs, centers["off6"], n_batch)}
    for arm in ("hist_peak", "pilot_peak"):
        if arm in arms_wanted and centers[arm] is not None:
            sel_idx[arm] = U.band(rest, xi_abs, centers[arm], n_batch)
    cal_match = {"C": C, "nu_pilot_replay": nu_p, "nu_pilot_record": run_rec["nu_pilot"],
                 "s_pilot_replay": s_p, "s_pilot_record": run_rec["s_pilot"],
                 "abs_err_nu_pilot": abs(nu_p - run_rec["nu_pilot"]),
                 "abs_err_s_pilot": abs(s_p - run_rec["s_pilot"]),
                 "pilot_hit_cap_replay": int(cap_p),
                 "centers_replay": centers, "centers_record": run_rec.get("xi_centers")}
    out = {"T": T, "seed": seed, "n_pilot": int(n_pilot), "n_batch": int(n_batch),
           "pilot_calibration_match": cal_match, "arms": {}}
    # kappa information carried by the pilot at the common reference (auxiliary)
    out["I_kk_pilot_at_ref"] = float(tau_nu_closed(U.margins(z, pilot, th_hist), nu_hist).sum())
    for arm, idx in sel_idx.items():
        k = np.searchsorted(rest, idx)             # rest is sorted (setdiff1d)
        bd = U.band_diag(xi_abs[k], ph[idx], y[idx], tiny[idx], centers.get(arm))
        rb = run_rec["arms"].get(arm, {}).get("batch")
        match = None
        if rb is not None:
            match = {key: {"replay": bd[key], "record": rb[key],
                           "abs_err": abs(bd[key] - rb[key])}
                     for key in ("xi_mean", "xi_median", "tie_frac")}
            match["ok"] = bool(match["xi_mean"]["abs_err"] <= 5e-4
                               and match["xi_median"]["abs_err"] <= 5e-4
                               and match["tie_frac"]["abs_err"] <= 5e-3)
        xi_ref = U.margins(z, idx, th_hist)        # margins at the COMMON reference
        z_supp = np.asarray(z[idx], np.float64) @ V
        crit = batch_criteria(z_supp, xi_ref, nu_hist, J_hist)
        crit["xi_ref_mean_abs"] = float(np.abs(xi_ref).mean())
        crit["batch_diag_replay"] = bd
        crit["replay_match"] = match
        out["arms"][arm] = crit
    # orderings under each criterion, and reorder flags vs the fixed-nu ordering
    arms = list(sel_idx)
    out["orderings"] = {}
    out["reorder_flags"] = {}
    for stat in ("trace", "min_eig"):
        for cname in ("fixed_nu", "schur_batch_only", "schur_with_hist"):
            vals = {a: out["arms"][a][cname][stat] for a in arms}
            out["orderings"][f"{cname}/{stat}"] = sorted(arms, key=lambda a: -vals[a])
        base = {a: out["arms"][a]["fixed_nu"][stat] for a in arms}
        for cname in ("schur_batch_only", "schur_with_hist"):
            cur = {a: out["arms"][a][cname][stat] for a in arms}
            flags = {}
            for peak in PEAK_ARMS:
                if peak in arms and "zero_band" in arms:
                    flags[f"zero_band_vs_{peak}"] = bool(
                        np.sign(base["zero_band"] - base[peak])
                        != np.sign(cur["zero_band"] - cur[peak]))
            out["reorder_flags"][f"{cname}/{stat}"] = flags
    return out


# ------------------------------------------------------------------ per setting

def run_setting(name, Ts, n_seeds, jobs, rank, out_dir, tag):
    t0 = time.time()
    rec_path = RECORDS[name]
    rec = json.load(open(os.path.join(HERE, rec_path)))
    prot = rec["protocol"]; model = rec["model"]; axis = rec["axis"]
    inputs = {"record": rec_path, "feats": rec["feats"], "meta": rec["meta"]}
    for k in ("split_file", "hist_exclude_file"):
        if prot.get(k):
            inputs[k] = prot[k]
    provenance = {k: {"path": p, "sha256": sha256_file(os.path.join(HERE, p))}
                  for k, p in inputs.items()}
    print(f"[{name}] provenance hashed [{time.time()-t0:.0f}s]", flush=True)
    z, y, ph, tiny, hist, pool, test, counts, med = load_data(prot, os.path.join(HERE, rec["feats"]),
                                                              os.path.join(HERE, rec["meta"]), axis)
    for k, v in counts.items():
        rv = rec["n"][k]
        if (abs(v - rv) > 1e-9 if isinstance(v, float) else v != rv):
            raise RuntimeError(f"[{name}] data replay mismatch on n[{k}]: replay {v} vs record {rv}")
    print(f"[{name}] data replay counts match record: {counts} [{time.time()-t0:.0f}s]", flush=True)

    # common reference: the record's history 'll' fit, recomputed deterministically
    C_h = float(rec["history"]["models"]["ll"]["C"])
    th_hist, nu_h, s_h, cap_h = A.fit_calibrated(z[hist], y[hist], ph[hist], C_h, 0, model)
    ev_hist = A.evaluate(th_hist, nu_h, np.asarray(z[test]), y[test], model)
    hist_match = {"C": C_h,
                  "nu_hist_replay": nu_h, "nu_hist_record": rec["nu_hist"],
                  "abs_err_nu_hist": abs(nu_h - rec["nu_hist"]),
                  "s_hist_replay": s_h, "s_hist_record": rec["history"]["models"]["ll"]["s"],
                  "abs_err_s_hist": abs(s_h - rec["history"]["models"]["ll"]["s"]),
                  "test_ll_replay": ev_hist["ternary_logloss"],
                  "test_ll_record": rec["history"]["models"]["ll"]["ternary_logloss"],
                  "abs_err_test_ll": abs(ev_hist["ternary_logloss"]
                                         - rec["history"]["models"]["ll"]["ternary_logloss"]),
                  "const_hist_replay": A.const_logloss(y[hist], y[test]),
                  "const_hist_record": rec["baselines"]["const_hist"]}
    print(f"[{name}] history replay: nu {nu_h:.6f} (rec {rec['nu_hist']:.6f}), "
          f"test ll {ev_hist['ternary_logloss']:.6f} (rec {hist_match['test_ll_record']:.6f}) "
          f"[{time.time()-t0:.0f}s]", flush=True)
    nu_hist = nu_h                                  # replayed value (matches record to fp noise)

    # rank-64 support: top eigenvectors of the uncentered history second moment
    G = np.zeros((z.shape[1], z.shape[1]), np.float64)
    for a in range(0, len(hist), 20_000):
        blk = np.asarray(z[hist[a:a + 20_000]], np.float64)
        G += blk.T @ blk
    w_ev, Q_ev = np.linalg.eigh(G)
    V = np.ascontiguousarray(Q_ev[:, ::-1][:, :rank])
    support = {"rank": rank, "basis": "top eigenvectors of uncentered history Gram sum_h z_h z_h^T",
               "eig_top3": [float(v) for v in w_ev[::-1][:3]],
               "eig_at_rank": float(w_ev[::-1][rank - 1]),
               "captured_energy_frac": float(w_ev[::-1][:rank].sum() / w_ev.sum())}
    # history kappa information at the reference (closed form) vs the record's numeric gate value
    J_hist = float(tau_nu_closed(U.margins(z, hist, th_hist), nu_hist).sum())
    gate = rec.get("gate", {})
    jmatch = {"J_hist_replay_closed_form": J_hist,
              "J_hist_record_numeric": gate.get("J_hist_total"),
              "rel_err": (abs(J_hist - gate["J_hist_total"]) / gate["J_hist_total"]
                          if gate.get("J_hist_total") else None),
              "J_crit_at_nu_hist": U.j_crit(nu_hist)}
    print(f"[{name}] support rank {rank} (energy {support['captured_energy_frac']:.3f}); "
          f"J_hist {J_hist:.2f} (rec {gate.get('J_hist_total')}) [{time.time()-t0:.0f}s]", flush=True)

    row_by_cell = {(r["T"], r["seed"]): r for r in rec["results"]}
    cells = [(T, s) for T in Ts for s in range(n_seeds) if (T, s) in row_by_cell]
    missing = [(T, s) for T in Ts for s in range(n_seeds) if (T, s) not in row_by_cell]
    if missing:
        print(f"[{name}] WARNING: cells absent from record, skipped: {missing}", flush=True)
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=min(jobs, 8), backend="multiprocessing", verbose=5)(
        delayed(replay_cell)(T, s, z, y, ph, tiny, pool, nu_hist, th_hist, V, J_hist,
                             model, row_by_cell[(T, s)], rec["arms"], None)
        for T, s in cells)

    # summary: replay-match maxima, per-arm means, reorder counts
    summary = {"replay_match": {}, "per_T": {}, "reorder_counts": {}}
    errs = {k: [] for k in ("xi_mean", "xi_median", "tie_frac")}
    n_ok = n_tot = 0
    for r in results:
        for arm, cr in r["arms"].items():
            if cr["replay_match"]:
                n_tot += 1; n_ok += int(cr["replay_match"]["ok"])
                for k in errs:
                    errs[k].append(cr["replay_match"][k]["abs_err"])
    summary["replay_match"] = {"batches_checked": n_tot, "batches_ok": n_ok,
                               "max_abs_err": {k: (float(np.max(v)) if v else None) for k, v in errs.items()},
                               "max_abs_err_nu_pilot": float(max(r["pilot_calibration_match"]["abs_err_nu_pilot"] for r in results)),
                               "history_match": hist_match, "J_hist_match": jmatch}
    for T in sorted({r["T"] for r in results}):
        rows = [r for r in results if r["T"] == T]
        arms = sorted({a for r in rows for a in r["arms"]})
        per_arm = {}
        for a in arms:
            sub = [r["arms"][a] for r in rows if a in r["arms"]]
            per_arm[a] = {f"{c}/{st}": float(np.mean([s_[c][st] for s_ in sub]))
                          for c in ("fixed_nu", "schur_batch_only", "schur_with_hist")
                          for st in ("trace", "min_eig")}
            per_arm[a]["n_seeds"] = len(sub)
            per_arm[a]["c_rank1_batch_only_mean"] = float(np.mean([s_["correction_batch_only"]["c_rank1"] for s_ in sub]))
            per_arm[a]["c_rank1_with_hist_mean"] = float(np.mean([s_["correction_with_hist"]["c_rank1"] for s_ in sub]))
            per_arm[a]["c_over_perp_median_batch_only_mean"] = float(np.mean(
                [s_["correction_batch_only"]["c_over_perp_median"] for s_ in sub]))
        summary["per_T"][str(T)] = {"per_arm_mean": per_arm}
        rc = {}
        for key in results[0]["reorder_flags"]:
            for pair in results[0]["reorder_flags"][key]:
                nn = sum(1 for r in rows if r["reorder_flags"][key].get(pair))
                dd = sum(1 for r in rows if pair in r["reorder_flags"][key])
                rc[f"{key}/{pair}"] = f"{nn}/{dd}"
        summary["reorder_counts"][str(T)] = rc

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception as e:
        git_head = f"unavailable ({e})"
    import scipy, sklearn
    out = {"script": os.path.basename(__file__), "setting": name, "axis": axis, "model": model,
           "estimator_statement": ESTIMATOR_STATEMENT.strip(),
           "env": {"python": sys.executable, "python_version": platform.python_version(),
                   "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                   "git_head": git_head,
                   "blas_threads": {k: os.environ.get(k) for k in
                                    ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
                   "jobs": jobs, "device": "cpu"},
           "provenance": provenance,
           "config": {"Ts": Ts, "seeds": n_seeds, "rank": rank, "selector_replayed": "ll",
                      "record_protocol": prot, "nu_hist_replay": nu_hist,
                      "J_hist": J_hist, "J_crit": U.j_crit(nu_hist),
                      "xi_star_hist": A.xi_star(nu_hist) if nu_hist > 3 else None,
                      "support": support, "data_counts": counts, "median_norm": med},
           "results": results, "summary": summary}
    ts = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"TIESCHUR_{name}{('_' + tag) if tag else ''}_{ts}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"[{name}] wrote {path} [{time.time()-t0:.0f}s]", flush=True)
    # console digest
    rm = summary["replay_match"]
    print(f"[{name}] replay match: {rm['batches_ok']}/{rm['batches_checked']} batches ok; "
          f"max errs {rm['max_abs_err']}", flush=True)
    for T, S in summary["per_T"].items():
        print(f"[{name}] T={T} arm order by trace: fixed_nu="
              f"{sorted(S['per_arm_mean'], key=lambda a: -S['per_arm_mean'][a]['fixed_nu/trace'])} "
              f"schur_with_hist={sorted(S['per_arm_mean'], key=lambda a: -S['per_arm_mean'][a]['schur_with_hist/trace'])}",
              flush=True)
        print(f"[{name}] T={T} reorder counts: {summary['reorder_counts'][T]}", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["adapted", "ultrachat"], choices=list(RECORDS))
    ap.add_argument("--Ts", type=int, nargs="+", default=[2000, 10000])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results", "robustness", "tieschur"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    for name in args.settings:
        run_setting(name, args.Ts, args.seeds, args.jobs, args.rank, args.out_dir, args.tag)


if __name__ == "__main__":
    main()
