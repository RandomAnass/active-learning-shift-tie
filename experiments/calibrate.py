#!/usr/bin/env python
"""Temperature calibration of the allocation fits at tilt 0.8 (robustness check).

Reuses the stored models and selections, refits only a scalar temperature per model on the pilot validation
fold, and reports calibrated deployment log loss.

Output: results/robustness/calibration_<timestamp>.json
"""
import json, os, sys, time
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "4")

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as P
import exp_alloc_design as E

RES = Path(__file__).resolve().parent / "results"
NORM = RES / "allocation_artifacts"
REC = {
    "shp_qwen": RES / "allocation_primary" / "shp_qwen.json",
    "uf_qwen": RES / "allocation_primary" / "uf_qwen.json",
    "hh_qwen": RES / "allocation_primary" / "hh_qwen.json",
}
ARMS = ["q_prop", "q_total", "pool_iw_realized", "opt_iw_plugin",
        "sandwich_a_u", "biasvar_u", "pool_prop"]
LAM = 0.8
LN2 = float(np.log(2.0))
SEED_BASE = E.SEED_BASE


def lam_tag(lam):
    return ("%g" % lam)


def q_weighted_ll(theta, Z, y, src, idx, q, tau):
    tot, wsum = 0.0, 0.0
    s = src[idx]
    for k, qk in q.items():
        if qk <= 0:
            continue
        ti = idx[s == k]
        if len(ti) == 0:
            continue
        tot += qk * P._log_loss(theta, Z[ti], y[ti], tau)
        wsum += qk
    return tot / wsum if wsum > 0 else float("nan")


def fit_tau_qweighted(theta, Z, y, src, val_idx, q):
    """Scalar temperature minimizing q-weighted per-source-mean val log loss.
    Sources absent from the val fold drop out; q is renormalized over the
    present sources.  Margins are computed once; tau only rescales them."""
    s = src[val_idx]
    groups = []
    for k, qk in q.items():
        if qk <= 0:
            continue
        ti = val_idx[s == k]
        if len(ti) == 0:
            continue
        m = Z[ti] @ theta
        groups.append((qk, m, y[ti]))
    if not groups:
        return 1.0, 0
    wsum = sum(g[0] for g in groups)

    def loss(logtau):
        tau = float(np.exp(logtau))
        tot = 0.0
        for qk, m, yy in groups:
            mm = m / tau
            ss = np.where(yy > 0.5, -mm, mm)
            tot += qk * float(np.mean(np.logaddexp(0.0, ss)))
        return tot / wsum

    r = minimize_scalar(loss, bounds=(-4.0, 4.0), method="bounded",
                        options={"xatol": 1e-6})
    return float(np.exp(r.x)), len(groups)


def fit_tau_unweighted(theta, Z, y, val_idx):
    m = Z[val_idx] @ theta
    yy = y[val_idx]

    def loss(logtau):
        mm = m / float(np.exp(logtau))
        ss = np.where(yy > 0.5, -mm, mm)
        return float(np.mean(np.logaddexp(0.0, ss)))

    r = minimize_scalar(loss, bounds=(-4.0, 4.0), method="bounded",
                        options={"xatol": 1e-6})
    return float(np.exp(r.x))


def sign_flip_p(x, n_mc=200000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_mc, len(x)))
    null = np.abs((flips * x).mean(axis=1))
    return float((np.sum(null >= obs - 1e-15) + 1) / (n_mc + 1))


def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(ranked, 1.0)
    return out


def main():
    t0 = time.time()
    out = {"script": Path(__file__).name, "lam": LAM, "arms": ARMS,
           "protocol": "temperature calibration on the pilot validation fold after an exact replay audit",
           "cells": {}}
    max_replay_err = 0.0
    for cell, rec_path in REC.items():
        rec = json.load(open(rec_path))
        cfg_sha = None
        # configuration sha prefixes the artifact filenames; recover from any
        # normalized filename via the record run rows in runs.parquet-free way:
        # take it from the selected_indices dir by matching seed/target/lam.
        rows = [r for r in rec["per_seed"] if abs(r["lam"] - LAM) < 1e-9]
        targets = sorted({r["target"] for r in rows})
        seeds = sorted({r["seed"] for r in rows})
        spec = E.CELLS[cell]
        print(f"=== {cell}: targets {targets}, {len(seeds)} seeds", flush=True)
        Zo, _, pid, src = P.load_cell(spec["dataset"], spec["encoder"])
        Z, y = P.orient(Zo, seed=SEED_BASE)
        del Zo
        budget = P.make_budget(int(rec["config"].get("T", 4000)))
        # find cfg sha prefix from files present
        probe = f"_s{seeds[0]}_{targets[0]}_lam{lam_tag(LAM)}.npz"
        cands = [f.name for f in (NORM / "selected_indices").glob("*" + probe)]
        pref = {c[: c.index("_s")] for c in cands}
        cell_res = {"targets": targets, "n_seeds": len(seeds), "rows": []}
        for target in targets:
            for seed in seeds:
                sel_file = None
                for pf in pref:
                    p_ = NORM / "selected_indices" / f"{pf}_s{seed}_{target}_lam{lam_tag(LAM)}.npz"
                    if p_.exists():
                        sel_file = p_
                        break
                assert sel_file is not None, (cell, target, seed)
                si = np.load(sel_file, allow_pickle=True)
                splits = P.make_splits(pid, src, seed=seed)
                fit1, val = P.draw_pilot(splits, budget, seed=seed)
                assert np.array_equal(np.sort(fit1), np.sort(si["fit1"])), \
                    f"pilot replay mismatch {cell} {target} s{seed}"
                test = np.asarray(si["test"])
                q = {k: float(v) for k, v in zip(si["q_keys"], si["q_vals"])}
                row = {"target": target, "seed": seed, "arms": {}}
                rrow = next(r for r in rows if r["seed"] == seed and r["target"] == target)
                for arm in ARMS:
                    mf = sel_file.name.replace(".npz", f"_{arm}.npz")
                    mp = NORM / "models" / mf
                    theta = np.load(mp)["coefficient"].astype(np.float64)
                    raw = q_weighted_ll(theta, Z, y, src, test, q, 1.0)
                    rec_val = rrow["arms"][arm]["q_ll"]
                    err = abs(raw - rec_val)
                    max_replay_err = max(max_replay_err, err)
                    assert err < 1e-6, (cell, target, seed, arm, err)  # BLAS summation-order tolerance
                    tau_q, nsrc = fit_tau_qweighted(theta, Z, y, src, val, q)
                    tau_u = fit_tau_unweighted(theta, Z, y, val)
                    cal_q = q_weighted_ll(theta, Z, y, src, test, q, tau_q)
                    cal_u = q_weighted_ll(theta, Z, y, src, test, q, tau_u)
                    row["arms"][arm] = {
                        "raw": raw, "tau_qval": tau_q, "cal_qval": cal_q,
                        "tau_uval": tau_u, "cal_uval": cal_u,
                        "val_sources_present": nsrc}
                cell_res["rows"].append(row)
            print(f"    {cell}/{target} done {time.time()-t0:.0f}s", flush=True)
        # aggregate: target-averaged within seed
        agg = {}
        for variant in ("raw", "cal_qval", "cal_uval"):
            per_arm = {}
            for arm in ARMS:
                by_seed = {}
                for row in cell_res["rows"]:
                    by_seed.setdefault(row["seed"], []).append(row["arms"][arm][variant])
                vals = np.array([np.mean(v) for _, v in sorted(by_seed.items())])
                per_arm[arm] = vals
            contrasts = {}
            for name, a, b in (("optiw_minus_pooliw", "opt_iw_plugin", "pool_iw_realized"),
                               ("optiw_minus_countmatch", "opt_iw_plugin", "q_total"),
                               ("biasvar_minus_sandwich", "biasvar_u", "sandwich_a_u")):
                d = per_arm[b] - per_arm[a]  # positive = first arm lower loss = favors first
                contrasts[name] = {"mean": float(d.mean()),
                                   "p_signflip": sign_flip_p(d)}
            ps = bh([contrasts[c]["p_signflip"] for c in contrasts])
            for c, padj in zip(contrasts, ps):
                contrasts[c]["p_bh3"] = float(padj)
            agg[variant] = {
                "abs_mean": {arm: float(per_arm[arm].mean()) for arm in ARMS},
                "contrasts": contrasts}
        cell_res["aggregate_lam0.8_target_avg"] = agg
        mean_tau = {arm: float(np.mean([r["arms"][arm]["tau_qval"]
                                        for r in cell_res["rows"]])) for arm in ARMS}
        cell_res["mean_tau_qval"] = mean_tau
        out["cells"][cell] = cell_res
        del Z, y, pid, src
    out["max_replay_abs_error"] = max_replay_err
    out["ln2"] = LN2
    out["runtime_s"] = time.time() - t0
    ts = time.strftime("%Y%m%d_%H%M%S")
    dest = RES / "robustness" / f"calibration_{ts}.json"
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\nwrote {dest}  (max replay err {max_replay_err:.2e}, {out['runtime_s']:.0f}s)")
    for cell in out["cells"]:
        a = out["cells"][cell]["aggregate_lam0.8_target_avg"]
        print(f"\n{cell}: raw -> calibrated (q-weighted-val tau) loss contrasts")
        for c in a["raw"]["contrasts"]:
            r_ = a["raw"]["contrasts"][c]
            k_ = a["cal_qval"]["contrasts"][c]
            print(f"  {c:26s} raw {r_['mean']:+.4f} (pBH {r_['p_bh3']:.4f})"
                  f"  cal {k_['mean']:+.4f} (pBH {k_['p_bh3']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
