#!/usr/bin/env python
"""Pair selection with ties on UltraFeedback aspect labels (Rao-Kupper likelihood).

Prompt-disjoint history / pool / test blocks; nu estimated on the history block. Arms: uniform, zero-margin
band, off-center band (xi*(6)), and bands at the peak of the history or pilot estimate of nu.

Usage:
    python run_uf_ties.py --axis truthfulness
"""
from __future__ import annotations
import argparse, json, os, platform, subprocess, sys, time
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np
from scipy import stats as sps
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_arena55k_ties as A   # helpers: xi_star, fit_dir, fit_scale_nu, oof_margins, fit_calibrated, evaluate, const_logloss, select_C

SPLIT_SEED = A.SPLIT_SEED
NU_OFF = 6.0


def band(rest, xi_abs, center, n):
    return rest[np.argsort(np.abs(xi_abs - center))[:n]]


def margins(z, idx, th, chunk=50_000):
    """z[idx] @ th without materialising z[idx] (z may be a large shared array)."""
    out = np.empty(len(idx), np.float64)
    for a in range(0, len(idx), chunk):
        out[a:a + chunk] = np.asarray(z[idx[a:a + chunk]]) @ th
    return out


def evaluate_xi(xi, nu, y, model):
    """A.evaluate on precomputed margins xi = z @ theta (same formulas, no matmul)."""
    lp, l0, lm = A.rk_logp(xi, nu, model)
    P = np.stack([lp, l0, lm], 1)
    pred = np.array([1, 0, -1])[P.argmax(1)]
    dec = y != 0
    return {"outcome_acc": float((pred == y).mean()),
            "decisive_pacc": float((np.sign(xi[dec]) == y[dec]).mean()),
            "ternary_logloss": A.rk_nll(xi, y, nu, model) / len(y),
            "tie_pred_frac": float((pred == 0).mean())}


def tau_nu(xi, nu, h=1e-4):
    """Fisher information about kappa = log(nu) per comparison at margin xi (Rao-Kupper),
    by central differences of the log-probabilities (checked against the closed form at xi = 0:
    tau_nu(0) = 2 nu^2 / ((nu - 1)(nu + 1)^2))."""
    xi = np.asarray(xi, float); kap = np.log(nu)
    def logp(k):
        lp, l0, lm = A.rk_true_logp(xi, np.exp(k)); return np.stack([lp, l0, lm], 1)
    P = np.exp(logp(kap)); d = (logp(kap + h) - logp(kap - h)) / (2 * h)
    return (P * d * d).sum(1)


def j_crit(nu):
    return 2 * nu ** 2 * (nu ** 2 + 3) / ((nu - 3) * (nu - 1) * (nu + 1) ** 3) if nu > 3 else float("inf")


def band_diag(xi_abs_sel, ph_sel, y_sel, tiny_sel, center):
    return {"xi_mean": float(xi_abs_sel.mean()), "xi_median": float(np.median(xi_abs_sel)),
            "outer_edge": float(np.abs(xi_abs_sel - center).max()) if center is not None else None,
            "n_prompts": int(len(np.unique(ph_sel))), "tie_frac": float((y_sel == 0).mean()),
            "tiny_frac": float(tiny_sel.mean())}


def run_cell(T, seed, z, y, ph, tiny, pool, test, y_hist, nu_hist, model, arms_wanted):
    n_pilot = min(2000, T // 3); n_batch = T - n_pilot
    rng = np.random.RandomState(1000 + seed)
    pilot = rng.choice(pool, n_pilot, replace=False)
    rest = np.setdiff1d(pool, pilot)
    uniform_idx = rng.choice(rest, n_batch, replace=False)
    picks, grid_rec, n_val, n_fit = A.select_C(z[pilot], y[pilot], ph[pilot], seed, model)
    row = {"T": T, "seed": seed, "n_pilot": int(n_pilot), "n_val": n_val, "n_fit": n_fit,
           "C_selected": {k: float(v) for k, v in picks.items()}, "C_grid_val": grid_rec, "runs": {}}
    yt = y[test]
    zt = np.asarray(z[test])                       # one copy of the test block per cell
    baselines = {"const_hist": A.const_logloss(y_hist, yt), "const_oracle": A.const_logloss(yt, yt),
                 "const_uniform": float(np.log(3))}
    row["baselines"] = baselines
    for sel in ("ll", "pacc"):
        C = picks[sel]
        if sel == "pacc" and C == picks["ll"]:
            row["runs"][sel] = {"same_as": "ll", "C": float(C)}; continue
        th_p, nu_p, s_p, cap_p = A.fit_calibrated(z[pilot], y[pilot], ph[pilot], C, seed, model)
        # th_p is temperature-scaled (fit_calibrated returns s * theta): these margins are on the
        # calibrated log-odds scale where xi*(nu) lives, as in the Arena control script
        xi_abs = np.abs(margins(z, rest, th_p))
        centers = {"zero_band": 0.0, "off6": A.xi_star(NU_OFF),
                   "hist_peak": A.xi_star(nu_hist) if nu_hist > 3 else None,
                   "pilot_peak": A.xi_star(nu_p) if nu_p > 3 else None}
        sel_idx = {"uniform": uniform_idx, "zero_band": rest[np.argsort(xi_abs)[:n_batch]],
                   "off6": band(rest, xi_abs, centers["off6"], n_batch)}
        degenerate = {}
        for arm in ("hist_peak", "pilot_peak"):
            if arm not in arms_wanted:
                continue
            if centers[arm] is None:
                degenerate[arm] = ("nu_hist" if arm == "hist_peak" else f"nu_pilot {nu_p:.2f}") + " <= 3: peak is zero margin"
            else:
                sel_idx[arm] = band(rest, xi_abs, centers[arm], n_batch)
        if s_p < 1e-3:
            degenerate["scale"] = f"pilot temperature s = {s_p:.2e}"
        pos = {r: k for k, r in enumerate(rest)}
        run = {"C": float(C), "nu_pilot": nu_p, "s_pilot": s_p, "pilot_hit_cap": int(cap_p),
               "xi_centers": centers, "degenerate": degenerate, "arms": {}}
        for arm, idx in sel_idx.items():
            tr = np.concatenate([pilot, idx]); ytr = y[tr]
            xi_oof, capped = A.oof_margins(z[tr], ytr, ph[tr], C, seed + 20_000)
            th, cap = A.fit_dir(z[tr], ytr, C)
            xi_t = zt @ th                             # unscaled test margins, reused by both calibrations
            pil_mask = np.zeros(len(tr), bool); pil_mask[:len(pilot)] = True
            k = np.array([pos[i] for i in idx])
            out = {"n_train": int(len(tr)), "hit_cap": int(capped + cap),
                   "train_tie_frac": float((ytr == 0).mean()), "const_train": A.const_logloss(ytr, yt),
                   "batch": band_diag(xi_abs[k], ph[idx], y[idx], tiny[idx], centers.get(arm))}
            for cal, mask in (("cal_train", None), ("cal_pilot", pil_mask)):
                m = np.ones(len(tr), bool) if mask is None else mask
                s, nu = A.fit_scale_nu(xi_oof[m], ytr[m], model)
                ev = evaluate_xi(s * xi_t, nu, yt, model)
                ev.update({"nu": nu, "s": s, "beats_const_hist": bool(ev["ternary_logloss"] < baselines["const_hist"])})
                out[cal] = ev
            run["arms"][arm] = out
        row["runs"][sel] = run
    return row


def paired(rows, sel, cal, a, b, key):
    va, vb = [], []
    for r in rows:
        run = r["runs"][sel]
        if "same_as" in run:
            run = r["runs"][run["same_as"]]
        if a in run["arms"] and b in run["arms"]:
            va.append(run["arms"][a][cal][key]); vb.append(run["arms"][b][cal][key])
    if len(va) < 2:
        return None
    d = np.array(va) - np.array(vb); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    t, p = sps.ttest_1samp(d, 0.0); q = sps.t.ppf(0.975, n - 1)
    return {"n": int(n), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "p": float(p),
            "ci95": [float(d.mean() - q * se), float(d.mean() + q * se)]}


def bh(pvals, q=0.05):
    """Benjamini-Hochberg step-up; returns a boolean list aligned with pvals."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); k = 0
    for rank, i in enumerate(order, 1):
        if p[i] <= q * rank / m:
            k = rank
    rej = np.zeros(m, bool); rej[order[:k]] = True
    return rej.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="results/uf_ternary_qwen.npy")
    ap.add_argument("--meta", default="results/uf_ternary_qwen_meta.npz")
    ap.add_argument("--axis", required=True, choices=("instruction_following", "honesty", "truthfulness", "helpfulness"))
    ap.add_argument("--Ts", type=int, nargs="+", default=[2000, 10000])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--model", choices=("davidson", "rk"), default="rk")
    ap.add_argument("--arms", nargs="+", default=["uniform", "zero_band", "off6", "hist_peak", "pilot_peak"])
    ap.add_argument("--tiny-rule", choices=("relative", "exact"), default="relative",
                    help="degenerate-row rule: 'relative' drops rows with norm <= 1%% of the median norm "
                         "(near-identical truncated responses); 'exact' drops exactly-zero rows only (the Arena rule)")
    ap.add_argument("--hist-max-prompts", type=int, default=None, help="cap the history block by prompts (recorded)")
    ap.add_argument("--split-file", default=None, help="npz with pid/part giving a fixed prompt assignment; rows of prompts absent from it are dropped")
    ap.add_argument("--hist-exclude-file", default=None, help="npy of prompt ids removed from the history block (reward-model training prompts)")
    ap.add_argument("--source", default=None, help="restrict every block to rows of this prompt source")
    ap.add_argument("--max-prompts", type=int, default=None, help="smoke test: use only the first N prompts")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    model = args.model
    t0 = time.time()
    zm = np.load(args.feats, mmap_mode="r")
    meta = np.load(args.meta, allow_pickle=True)
    aspects = list(meta["aspects"]); ax = aspects.index(args.axis)
    lab = meta["labels"][:, ax].astype(int); pid = meta["prompt_ids"].astype(int); flag = meta["flag"]
    # row norms (chunked over the memmap) for the degenerate-row rule
    norms = np.empty(len(zm), np.float32)
    for a in range(0, len(zm), 50_000):
        blk = np.asarray(zm[a:a + 50_000]); norms[a:a + 50_000] = np.linalg.norm(blk, axis=1)
    finite = np.isfinite(norms)
    med = float(np.median(norms[finite & (norms > 0)]))
    tiny_thr = 0.01 * med if args.tiny_rule == "relative" else 1e-6
    tiny_all = finite & (norms <= tiny_thr)
    keep = (lab != 9) & finite & ~tiny_all
    if args.source:      # single-source cell (the split file still fixes the block of every prompt)
        keep &= meta["source"].astype(str) == args.source
    if args.max_prompts:
        keep &= pid < args.max_prompts
    idx_keep = np.where(keep)[0]
    z = np.ascontiguousarray(zm[idx_keep]); del zm
    y = lab[idx_keep].copy(); ph = pid[idx_keep].astype(str)
    # pair orientation: a fixed random flip (the cache is oriented by the overall score, which
    # would make the decisive labels one-sided); ternary labels flip sign, ties stay ties
    flip = np.random.RandomState(SPLIT_SEED + 7).rand(len(z)) < 0.5
    z[flip] *= -1; y[flip] *= -1
    n_tiny = int((tiny_all & (lab != 9) & ((pid < args.max_prompts) if args.max_prompts else True)).sum())
    tiny = norms[idx_keep] <= 0.01 * med   # near-degenerate rows kept under the 'exact' rule; per-arm batch diagnostic
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"axis {args.axis}: {len(z)} pairs kept; dropped {int((lab == 9).sum())} missing-rating rows and "
          f"{n_tiny} degenerate rows (rule {args.tiny_rule}, threshold {tiny_thr:.3g}, median norm {med:.1f}); "
          f"tie fraction {(y == 0).mean():.3f}; reconstructed rows {(flag[idx_keep] == 2).mean():.3f}; "
          f"flipped {flip.mean():.3f}  [{time.time()-t0:.0f}s]", flush=True)
    groups = np.unique(ph)
    if args.split_file:      # fixed prompt assignment from a canonical split file
        sf = np.load(args.split_file, allow_pickle=True)
        smap = {str(int(p_)): str(s_) for p_, s_ in zip(sf["pid"], sf["part"])}
        part = np.array([smap.get(g, "drop") for g in ph])
        print(f"split file {args.split_file}: {int((part == 'drop').sum())} rows of prompts outside the canonical universe dropped", flush=True)
    else:
        gperm = np.random.RandomState(SPLIT_SEED).permutation(len(groups))
        n_h, n_p = int(0.3 * len(groups)), int(0.5 * len(groups))
        gset = {g: ("hist" if i < n_h else "pool" if i < n_h + n_p else "test") for i, g in enumerate(groups[gperm])}
        part = np.array([gset[g] for g in ph])
    hist, pool, test = (np.where(part == s)[0] for s in ("hist", "pool", "test"))
    if args.hist_exclude_file:
        ex_ = np.load(args.hist_exclude_file).astype(int).astype(str)
        n0_ = len(hist); hist = hist[~np.isin(ph[hist], ex_)]
        print(f"history block: {n0_ - len(hist)} rows of {len(ex_)} excluded prompts removed (reward-model training prompts)", flush=True)
    if args.hist_max_prompts:
        hp = np.unique(ph[hist]); hp = hp[np.random.RandomState(SPLIT_SEED + 1).permutation(len(hp))[:args.hist_max_prompts]]
        hist = hist[np.isin(ph[hist], hp)]
    print(f"hist {len(hist)}  pool {len(pool)}  test {len(test)}", flush=True)
    picks_h, grid_h, _, _ = A.select_C(z[hist], y[hist], ph[hist], 0, model)
    history = {"C_selected": {k: float(v) for k, v in picks_h.items()}, "C_grid_val": grid_h, "models": {}}
    th_hist = {}
    for sel in ("ll", "pacc"):
        C = picks_h[sel]
        th_h, nu_h, s_h, cap_h = A.fit_calibrated(z[hist], y[hist], ph[hist], C, 0, model)
        ev = A.evaluate(th_h, nu_h, z[test], y[test], model)
        ev.update({"nu": nu_h, "s": s_h, "C": float(C), "hit_cap": int(cap_h)})
        history["models"][sel] = ev; th_hist[sel] = th_h
        print(f"history[{sel}] C={C:g} nu_hat={nu_h:.3f} test ll={ev['ternary_logloss']:.4f} pacc={ev['decisive_pacc']:.4f} "
              f"outcome_acc={ev['outcome_acc']:.4f}  [{time.time()-t0:.0f}s]", flush=True)
    nu_hist = history["models"]["ll"]["nu"]
    const_hist = A.const_logloss(y[hist], y[test])
    above = bool(nu_hist > 3.0)
    # primary family, by rule, before any arm is run: above the transition the chess family
    # (selector minus zero_band on ternary outcome accuracy, both budgets); below it the Arena family
    if above:
        family = [("uniform", "zero_band", "+"), ("hist_peak", "zero_band", "+"), ("pilot_peak", "zero_band", "+")]
        family_name = "above-threshold: {uniform, hist_peak, pilot_peak} - zero_band (predicted > 0), BH over budgets x contrasts"
    else:
        family = [("zero_band", "off6", "+")]
        family_name = "below-threshold: zero_band - off6 (predicted > 0), BH over budgets"
    # pool gate (as for MultiPref): support near the predicted peak and calibration of the history model
    xi_pool = np.abs(margins(z, pool, th_hist["ll"]))
    n_batch_max = max(args.Ts) - min(2000, max(args.Ts) // 3)
    gate = {"calibration_history_beats_const": bool(history["models"]["ll"]["ternary_logloss"] < const_hist)}
    if above:
        xs = A.xi_star(nu_hist)
        n_near = int(((xi_pool > 0.5 * xs) & (xi_pool < 1.5 * xs)).sum())
        gate.update({"xi_star_hist": xs, "pool_rows_near_peak": n_near, "n_batch_max": int(n_batch_max),
                     "support_ok": bool(n_near >= n_batch_max)})
        # scalar criterion: prior information about log nu per acquired comparison vs J_crit(nu_hist)
        xi_h = margins(z, hist, th_hist["ll"])
        J_tot = float(tau_nu(xi_h, nu_hist).sum())
        gate["J_hist_total"] = J_tot; gate["J_crit"] = j_crit(nu_hist)
        gate["J_per_acquired"] = {str(T): J_tot / (T - min(2000, T // 3)) for T in args.Ts}
        gate["tau_at_zero_check"] = {"numeric": float(tau_nu(np.array([0.0]), nu_hist)[0]),
                                     "closed_form": 2 * nu_hist ** 2 / ((nu_hist - 1) * (nu_hist + 1) ** 2)}
    print(f"constant predictor (history freqs) test ll = {const_hist:.4f}; test entropy = {A.const_logloss(y[test], y[test]):.4f}; "
          f"nu_hist(ll) = {nu_hist:.3f} ({'above' if above else 'below'} threshold); gate = {gate}", flush=True)

    cells = [(T, s) for T in args.Ts for s in range(args.seeds)]
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=args.jobs, backend="multiprocessing", verbose=5)(
        delayed(run_cell)(T, s, z, y, ph, tiny, pool, test, y[hist], nu_hist, model, args.arms) for T, s in cells)

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception as e:
        git_head = f"unavailable ({e})"
    import scipy, sklearn
    env = {"python": sys.executable, "python_version": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "sklearn": sklearn.__version__, "git_head": git_head,
           "blas_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
           "jobs": args.jobs, "device": "cpu"}
    out = {"script": os.path.basename(__file__), "axis": args.axis, "model": model, "env": env,
           "feats": args.feats, "meta": args.meta, "arms": args.arms,
           "family_rule": family_name, "family": family, "above_threshold": above,
           "protocol": {"C_grid": list(A.C_GRID), "val_frac_pilot": A.VAL_FRAC, "k_folds_oof": A.K_FOLDS,
                        "split": "prompt-disjoint 30/50/20, SPLIT_SEED 0", "hist_max_prompts": args.hist_max_prompts, "split_file": args.split_file, "hist_exclude_file": args.hist_exclude_file, "source": args.source,
                        "max_prompts": args.max_prompts, "clipping": "none (log-domain)",
                        "orientation": "fixed random flip, RandomState(SPLIT_SEED + 7)",
                        "degenerate_rule": args.tiny_rule, "degenerate_threshold": tiny_thr, "median_norm": med,
                        "degenerate_rows_dropped": n_tiny, "missing_rating_rows": int((lab == 9).sum())},
           "n": {"kept": int(len(z)), "hist": int(len(hist)), "pool": int(len(pool)), "test": int(len(test)),
                 "tie_fraction": float((y == 0).mean()), "reconstructed_fraction": float((flag[idx_keep] == 2).mean())},
           "nu_off": NU_OFF, "xi_off": A.xi_star(NU_OFF), "nu_hist": nu_hist, "gate": gate,
           "baselines": {"const_hist": const_hist, "const_oracle": A.const_logloss(y[test], y[test]), "const_uniform": float(np.log(3))},
           "history": history, "results": results, "summary": {}}
    def get_run(r, sel):
        run = r["runs"][sel]
        return r["runs"][run["same_as"]] if "same_as" in run else run
    arms_present = [a for a in args.arms if any(a in get_run(r, "ll")["arms"] for r in results)]
    for sel in ("ll", "pacc"):
        for cal in ("cal_train", "cal_pilot"):
            S = {}
            for T in sorted({r["T"] for r in results}):
                rows = [r for r in results if r["T"] == T]
                per_arm = {}
                for a in arms_present:
                    vals = {}
                    for key in ("ternary_logloss", "outcome_acc", "decisive_pacc", "tie_pred_frac", "nu"):
                        v = [get_run(r, sel)["arms"][a][cal][key] for r in rows if a in get_run(r, sel)["arms"]]
                        vals[key] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n": len(v)} if v else None
                    bc = [get_run(r, sel)["arms"][a][cal]["beats_const_hist"] for r in rows if a in get_run(r, sel)["arms"]]
                    vals["beats_const_hist"] = f"{sum(bc)}/{len(bc)}"
                    bd = [get_run(r, sel)["arms"][a]["batch"] for r in rows if a in get_run(r, sel)["arms"]]
                    vals["batch"] = {k: (float(np.mean(vv)) if (vv := [b[k] for b in bd if b[k] is not None]) else None) for k in bd[0]} if bd else None
                    per_arm[a] = vals
                contrasts = {}
                for a in arms_present:
                    for b in arms_present:
                        if a >= b:
                            continue
                        for key in ("outcome_acc", "decisive_pacc", "ternary_logloss"):
                            c = paired(rows, sel, cal, a, b, key)
                            if c:
                                contrasts[f"{a}-vs-{b}/{key}"] = c
                S[str(T)] = {"per_arm": per_arm, "contrasts": contrasts}
            fam = []
            for T in S:
                for a, b, sign in family:
                    key_ab, key_ba = f"{a}-vs-{b}/outcome_acc", f"{b}-vs-{a}/outcome_acc"
                    if key_ab in S[T]["contrasts"]:
                        c = S[T]["contrasts"][key_ab]; mean = c["mean"]
                    elif key_ba in S[T]["contrasts"]:
                        c = S[T]["contrasts"][key_ba]; mean = -c["mean"]
                    else:
                        continue
                    fam.append({"T": T, "contrast": f"{a}-{b}", "mean_pp": 100 * mean, "predicted_sign": sign, "p": c["p"], "n": c["n"]})
            flags = bh([f["p"] for f in fam]) if fam else []
            for f, g in zip(fam, flags):
                f["bh_significant"] = bool(g)
            status = "ok" if len(fam) == len(family) * len(S) else ("empty" if not fam else f"partial ({len(fam)} of {len(family) * len(S)} tests)")
            out["summary"][f"{sel}/{cal}"] = {"per_T": S, "primary_family": fam, "primary_family_status": status}
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out_dir, f"UF_TIES_{args.axis.upper()}{('_' + args.tag) if args.tag else ''}_{ts}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"wrote {path}  [{time.time()-t0:.0f}s]")
    for k, v in out["summary"].items():
        print(k, v["primary_family_status"], json.dumps([{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in f.items()} for f in v["primary_family"]]))


if __name__ == "__main__":
    main()
