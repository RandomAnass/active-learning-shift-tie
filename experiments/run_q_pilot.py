"""Deployment-proportional arms with the deployment mixture q also used for the pilot.

    q_prop_shared  pool-proportional pilot, batch from q (reference)
    q_pilot        pilot and batch from q
    q_prune        pool-proportional pilot cut to q shares, batch from q

Usage:
    python run_q_pilot.py --cells shp_qwen uf_qwen hh_qwen --T 4000 --seeds 20
"""
import argparse, os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
sys.path.insert(0, ".")
import protocol as P
from exp_alloc_design import CELLS, SEED_BASE, MIN_SOURCE_TEST, draw_by_alloc, counts_from_frac

_SHARED = {}

def _quota_draw(idx_by, frac, total, rng):
    return draw_by_alloc(idx_by, counts_from_frac(frac, list(idx_by.keys()), total), rng)

def _eval(theta, Z, y, src, test, q, ks, target):
    acc_q = ll_q = wsum = 0.0; per = {}
    for k in ks:
        ti = test[src[test] == k]
        if len(ti) < MIN_SOURCE_TEST or q[k] <= 0: continue
        mm = Z[ti] @ theta
        a = float(np.mean((mm > 0) == (y[ti] > 0.5))); per[k] = a
        acc_q += q[k] * a; ll_q += q[k] * P._log_loss(theta, Z[ti], y[ti], 1.0); wsum += q[k]
    return {"q_acc": acc_q / max(wsum, 1e-12), "q_ll": ll_q / max(wsum, 1e-12), "target_acc": per.get(target)}

def run_seed(T, target, lam, seed):
    Z, y, pid, src = _SHARED["Z"], _SHARED["y"], _SHARED["pid"], _SHARED["src"]
    splits = P.make_splits(pid, src, seed=seed); budget = P.make_budget(T)
    # --- shared pool-proportional pilot (identical to exp_alloc_design) and its ridge
    fit1, val = P.draw_pilot(splits, budget, seed=seed)
    C_shared, _ = P.select_C(Z, y, pid, fit1, val, score="pairwise_acc")
    mask = np.zeros(len(Z), bool); mask[splits.acq_fit] = True; mask[fit1] = False
    cand = np.flatnonzero(mask); src_c = src[cand]
    ks = [k for k in np.unique(src_c) if (src_c == k).sum() >= 50 and k != ""]
    if target not in ks: return None
    idx_by = {k: cand[src_c == k] for k in ks}
    pi = {k: len(idx_by[k]) / len(cand) for k in ks}
    q = {k: (1 - lam) * pi[k] + lam * (1.0 if k == target else 0.0) for k in ks}
    n1, n2 = len(fit1), budget.T_acq
    out = {"seed": seed, "T": T, "target": target, "lam": lam, "C_shared": float(C_shared), "pi_target": pi[target],
           "n_pilot_fit": int(n1), "n_val": int(len(val)), "n_batch": int(n2), "arms": {}}
    test = splits.test
    # --- arm 1: q_prop_shared
    rng = np.random.RandomState(seed * 977 + 11)
    batch = _quota_draw(idx_by, q, n2, rng)
    train = np.concatenate([fit1, batch]); theta = P.fit(Z[train], y[train], C_shared)
    a = _eval(theta, Z, y, src, test, q, ks, target)
    mix = {k: float((src[train] == k).mean()) for k in ks}
    a.update({"n_train": int(len(train)), "mix_target": mix[target], "mix_l1_to_q": float(sum(abs(mix[k] - q[k]) for k in ks))})
    out["arms"]["q_prop_shared"] = a
    # --- arm 2: q_pilot ("q throughout")
    rng = np.random.RandomState(seed * 977 + 23)
    af = splits.acq_fit; av = splits.acq_val
    idx_fit_by = {k: af[src[af] == k] for k in ks}; idx_val_by = {k: av[src[av] == k] for k in ks if (src[av] == k).sum() > 0}
    fit1_q = _quota_draw(idx_fit_by, q, n1, rng)
    val_q = _quota_draw(idx_val_by, {k: q[k] for k in idx_val_by}, len(val), rng)
    C_q, _ = P.select_C(Z, y, pid, fit1_q, val_q, score="pairwise_acc")
    mask2 = np.zeros(len(Z), bool); mask2[af] = True; mask2[fit1_q] = False
    cand2 = np.flatnonzero(mask2); idx_by2 = {k: cand2[src[cand2] == k] for k in ks}
    batch = _quota_draw(idx_by2, q, n2, rng)
    train = np.concatenate([fit1_q, batch]); theta = P.fit(Z[train], y[train], C_q)
    a = _eval(theta, Z, y, src, test, q, ks, target)
    mix = {k: float((src[train] == k).mean()) for k in ks}
    a.update({"C": float(C_q), "n_train": int(len(train)), "mix_target": mix[target], "mix_l1_to_q": float(sum(abs(mix[k] - q[k]) for k in ks))})
    out["arms"]["q_pilot"] = a
    # --- arm 3: q_prune (shared pilot and ridge; pilot cut to q shares; budget refilled from q)
    rng = np.random.RandomState(seed * 977 + 37)
    keep_counts = counts_from_frac(q, ks, n1)
    kept = []
    for k in ks:
        rows = fit1[src[fit1] == k]
        want = min(len(rows), keep_counts.get(k, 0))
        if want > 0: kept.append(rows[rng.choice(len(rows), want, replace=False)] if want < len(rows) else rows)
    fit1_p = np.concatenate(kept) if kept else fit1[:0]
    n_refill = n2 + (n1 - len(fit1_p))
    batch = _quota_draw(idx_by, q, n_refill, rng)   # candidates exclude the whole shared pilot (dropped rows are spent labels)
    train = np.concatenate([fit1_p, batch]); theta = P.fit(Z[train], y[train], C_shared)
    a = _eval(theta, Z, y, src, test, q, ks, target)
    mix = {k: float((src[train] == k).mean()) for k in ks}
    a.update({"n_train": int(len(train)), "n_pilot_kept": int(len(fit1_p)), "n_dropped": int(n1 - len(fit1_p)),
              "mix_target": mix[target], "mix_l1_to_q": float(sum(abs(mix[k] - q[k]) for k in ks))})
    out["arms"]["q_prune"] = a
    return out

def summarise(rows):
    rows = [r for r in rows if r]; out = {}
    for (tgt, lam) in sorted({(r["target"], r["lam"]) for r in rows}):
        sub = [r for r in rows if r["target"] == tgt and r["lam"] == lam]
        base = np.array([r["arms"]["q_prop_shared"]["q_acc"] for r in sub]); cell = {"n": len(sub), "q_prop_shared_q_acc": float(base.mean())}
        for arm in ("q_pilot", "q_prune"):
            d = np.array([r["arms"][arm]["q_acc"] for r in sub]) - base
            cell[arm] = {"vs_qprop_pp": P.paired_t(d), "mix_l1_to_q": float(np.mean([r["arms"][arm]["mix_l1_to_q"] for r in sub])),
                         "q_ll_diff": float(np.mean([r["arms"][arm]["q_ll"] - r["arms"]["q_prop_shared"]["q_ll"] for r in sub]))}
        cell["q_prop_shared_mix_l1_to_q"] = float(np.mean([r["arms"]["q_prop_shared"]["mix_l1_to_q"] for r in sub]))
        out[f"{tgt}@lam{lam}"] = cell
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["shp_qwen"]); ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--targets", nargs="+", default=None); ap.add_argument("--lambdas", nargs="+", type=float, default=[0.5, 0.8, 1.0])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    import multiprocessing as mp
    for name in args.cells:
        spec = CELLS[name]; t0 = time.time()
        Zo, _, pid, src = P.load_cell(spec["dataset"], spec["encoder"]); Z, y = P.orient(Zo, seed=SEED_BASE)
        _SHARED.update(Z=Z, y=y, pid=pid, src=src)
        seeds = P.seed_schedule(args.seeds, SEED_BASE)
        jobs = [(args.T, t, l, s) for t in args.targets for l in args.lambdas for s in seeds]
        with mp.get_context("fork").Pool(args.workers) as pool:
            rows = pool.starmap(run_seed, jobs)
        summ = summarise(rows)
        for k, c in summ.items():
            print(f"  {k:<28} q_prop {c['q_prop_shared_q_acc']:.4f} (L1 to q {c['q_prop_shared_mix_l1_to_q']:.3f}) | "
                  f"q_pilot {100*c['q_pilot']['vs_qprop_pp']['mean']:+.2f}pp (p={c['q_pilot']['vs_qprop_pp']['p']:.3g}, L1 {c['q_pilot']['mix_l1_to_q']:.3f}) | "
                  f"q_prune {100*c['q_prune']['vs_qprop_pp']['mean']:+.2f}pp (p={c['q_prune']['vs_qprop_pp']['p']:.3g}, L1 {c['q_prune']['mix_l1_to_q']:.3f})", flush=True)
        path = P.write_record("QPILOT" + args.tag, {"tag": name, **spec, "T": args.T},
                              {"seeds": args.seeds, "lambdas": list(args.lambdas), "targets": args.targets},
                              [r for r in rows if r], summ, "run_q_pilot.py", t0)
        print(f"    wrote {path.name}  [{time.time()-t0:.0f}s]", flush=True); _SHARED.clear(); del Z, Zo
    return 0

if __name__ == "__main__":
    sys.exit(main())
