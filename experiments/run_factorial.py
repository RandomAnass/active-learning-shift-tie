"""Allocation-versus-selection factorial (2 x 2).

Arms: pool-proportional or margin-realized source counts, crossed with uniform or smallest-|margin|
selection within source. The total effect splits per seed into allocation, selection and interaction.

Usage:
    python run_factorial.py --cells all --seeds 30
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Cap BLAS threads BEFORE numpy is imported.  Each seed is already its own
# process, so multi-threaded BLAS inside a worker only oversubscribes the
# machine: with 2 workers left uncapped each took 25 cores and the
# machine thrashed.  One thread per worker, parallelism across seeds.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import protocol as P  # noqa: E402

ARMS = ("P", "R", "Q", "F")
ARM_LABEL = {
    "P": "PASSIVE (pool-proportion quotas, uniform within source)",
    "R": "ALLOCATION-ONLY (margin-realised counts, uniform within source)",
    "Q": "SELECTION-ONLY (pool-proportion quotas, smallest margin within)",
    "F": "FULL-ACTIVE (margin two-phase; the paper's selector)",
}

CELLS = {
    "shp_qwen_T2000":   dict(dataset="shp", encoder="qwen", T=2000),
    "shp_qwen_T10000":  dict(dataset="shp", encoder="qwen", T=10000),
    "shp_qwen_T20000":  dict(dataset="shp", encoder="qwen", T=20000),
    "uf_qwen_T2000":    dict(dataset="uf", encoder="qwen", T=2000),
    "uf_qwen_T20000":   dict(dataset="uf", encoder="qwen", T=20000),
    "shp_mistral_T2000": dict(dataset="shp", encoder="mistral", T=2000),
}

SEED_BASE = 700          # fresh block, so nothing here reuses a tuned-on seed
REF_MAX = 20000          # rows for the reference model; >> any budgeted arm
MIN_SOURCE_PAIRS = 50    # a source below this gets folded into the remainder


# ---------------------------------------------------------------------------
# Arm mechanics
# ---------------------------------------------------------------------------

def _quota_counts(sources: np.ndarray, order: list[str], total: int,
                  weights: np.ndarray) -> dict[str, int]:
    """
    Largest-remainder apportionment of `total` across `order` under `weights`.
    Deterministic, and the counts sum to `total` exactly.
    """
    w = weights / weights.sum()
    raw = w * total
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    if rem > 0:
        frac = raw - base
        for i in np.argsort(-frac)[:rem]:
            base[i] += 1
    return dict(zip(order, base.tolist()))


def _take(idx_by_source: dict[str, np.ndarray], counts: dict[str, int],
          margins_by_source: dict[str, np.ndarray] | None,
          rng: np.random.RandomState) -> np.ndarray:
    """
    Draw `counts[k]` rows from each source: uniformly when `margins_by_source`
    is None, otherwise the smallest-|margin| rows.  Any shortfall in a source is
    made up from the global remainder so that every arm spends the full budget.
    """
    picked, short = [], 0
    used: set[int] = set()
    for k, idx in idx_by_source.items():
        want = counts.get(k, 0)
        if want <= 0:
            continue
        if want >= len(idx):
            picked.append(idx)
            used.update(idx.tolist())
            short += want - len(idx)
            continue
        if margins_by_source is None:
            sel = idx[rng.choice(len(idx), want, replace=False)]
        else:
            sel = idx[np.argsort(margins_by_source[k], kind="stable")[:want]]
        picked.append(sel)
        used.update(sel.tolist())
    out = np.concatenate(picked) if picked else np.array([], dtype=int)
    if short > 0:
        pool = np.concatenate(list(idx_by_source.values()))
        spare = np.array([i for i in pool.tolist() if i not in used])
        if len(spare):
            extra = spare[rng.choice(len(spare), min(short, len(spare)),
                                     replace=False)]
            out = np.concatenate([out, extra])
    return out


def run_seed(Z: np.ndarray, y: np.ndarray, prompt_ids: np.ndarray,
             source: np.ndarray, T: int, seed: int, tuning: str,
             common_C: float, C_ref: float, score: str) -> dict:
    """One seed: four arms plus the shared pilot, tuning, reference and metrics."""
    splits = P.make_splits(prompt_ids, source, seed=seed)
    budget = P.make_budget(T)

    acq = splits.acq
    if len(acq) < T + 1000:
        raise RuntimeError(f"acq block too small ({len(acq)}) for T={T}")

    # --- shared pilot (common random numbers across all four arms) ----------
    fit1, val = P.draw_pilot(splits, budget, seed=seed)

    # --- tuning: once per (cell, seed), frozen across arms (Rule C-1) -------
    C, tune_rec = P.select_C(Z, y, prompt_ids, fit1, val,
                             mode=tuning, common_C=common_C, score=score)

    theta_pilot = P.fit(Z[fit1], y[fit1], C)

    # --- candidates and their per-source structure -------------------------
    # Candidates come from acq_fit only: acq_val is the prompt-disjoint
    # validation fold and must not be acquirable.
    mask = np.zeros(len(Z), bool)
    mask[splits.acq_fit] = True
    mask[fit1] = False
    cand = np.flatnonzero(mask)
    margins = np.abs(Z[cand] @ theta_pilot)

    src_c = source[cand]
    keep = [k for k, c in Counter(src_c.tolist()).items()
            if c >= MIN_SOURCE_PAIRS and k != ""]
    order = sorted(keep)
    idx_by_source = {k: cand[src_c == k] for k in order}
    mar_by_source = {k: margins[src_c == k] for k in order}
    pool_w = np.array([len(idx_by_source[k]) for k in order], float)
    n_acq = min(budget.T_acq, sum(len(v) for v in idx_by_source.values()))

    # --- F: global smallest-margin thresholding ----------------------------
    keep_mask = np.isin(cand, np.concatenate(list(idx_by_source.values())))
    cand_k, mar_k = cand[keep_mask], margins[keep_mask]
    sel_F = cand_k[np.argsort(mar_k, kind="stable")[:n_acq]]
    realised = Counter(source[sel_F].tolist())
    counts_F = {k: int(realised.get(k, 0)) for k in order}

    # --- the other three arms ----------------------------------------------
    counts_pool = _quota_counts(src_c, order, n_acq, pool_w)
    rng_P = np.random.RandomState(seed * 7919 + 1)
    rng_R = np.random.RandomState(seed * 7919 + 2)
    sel_P = _take(idx_by_source, counts_pool, None, rng_P)
    sel_R = _take(idx_by_source, counts_F, None, rng_R)
    sel_Q = _take(idx_by_source, counts_pool, mar_by_source, None)

    # F rebuilt from its own realized counts must equal F (exact factorial).
    sel_F_rebuilt = _take(idx_by_source, counts_F, mar_by_source, None)
    if set(sel_F.tolist()) != set(sel_F_rebuilt.tolist()):
        raise AssertionError("arm F is not the margin-counts x margin-within corner")

    # --- reference model on the independent ref block -----------------------
    ref = splits.ref
    rng_ref = np.random.RandomState(seed)
    if len(ref) > REF_MAX:
        ref = ref[rng_ref.choice(len(ref), REF_MAX, replace=False)]
    theta_ref = P.fit(Z[ref], y[ref], C_ref)
    test = splits.test
    H_test = P.test_hessian(theta_ref, Z[test], seed=seed)

    # --- fit, calibrate and evaluate every arm ------------------------------
    out = {"seed": seed, "C": float(C), "C_ref": float(C_ref),
           "tuning": tune_rec, "n_acq": int(n_acq),
           "n_sources": len(order), "arms": {}}
    sels = {"P": sel_P, "R": sel_R, "Q": sel_Q, "F": sel_F}
    for arm in ARMS:
        train = np.concatenate([fit1, sels[arm]])
        theta = P.fit(Z[train], y[train], C)
        tau = P.fit_temperature(theta, Z[val], y[val])
        m = P.evaluate(theta, tau, Z[test], y[test], theta_ref=theta_ref,
                       H_test=H_test, n_labels_charged=T,
                       C_selected=C, n_fit=len(train))
        # per-source test metrics, for a deployment-mixture sweep (no refitting)
        per_src = {}
        for k in order:
            ti = test[source[test] == k]
            if len(ti) < 30:
                continue
            mm = Z[ti] @ theta
            per_src[k] = {
                "n": int(len(ti)),
                "pairwise_acc": float(np.mean((mm > 0) == (y[ti] > 0.5))),
                "log_loss_cal": P._log_loss(theta, Z[ti], y[ti], tau),
                "log_loss_ref": P._log_loss(theta_ref, Z[ti], y[ti], 1.0),
            }
        out["arms"][arm] = {"metrics": m, "per_source": per_src,
                            "n_train": int(len(train))}

    out["allocation_shift"] = {
        k: {"pool": float(counts_pool.get(k, 0)) / max(n_acq, 1),
            "active": float(counts_F.get(k, 0)) / max(n_acq, 1)}
        for k in order}
    out["pi_test"] = splits.pi("test")
    return out


# ---------------------------------------------------------------------------

def summarise(per_seed: list[dict]) -> dict:
    """Shapley decomposition on both metrics, plus the per-source deltas."""
    summ = {}
    for metric, sign in (("pairwise_acc", +1), ("excess_log_loss_cal", -1),
                         ("log_loss_cal", -1), ("quad_risk", -1)):
        try:
            vals = {a: np.array([sign * s["arms"][a]["metrics"][metric]
                                 for s in per_seed], float) for a in ARMS}
        except KeyError:
            continue
        if not np.all(np.isfinite(np.concatenate(list(vals.values())))):
            continue
        summ[metric] = P.shapley_factorial(vals["P"], vals["R"], vals["Q"],
                                           vals["F"], n_boot=10000, seed=0)
    return summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tuning", default="task_tuned",
                    choices=["task_tuned", "common_C"])
    ap.add_argument("--common-C", type=float, default=0.01)
    ap.add_argument("--score", default="pairwise_acc",
                    choices=["pairwise_acc", "log_loss"],
                    help="the comparison's PRIMARY metric; the ridge "
                         "is selected under it and both criteria are recorded")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    names = list(CELLS) if args.cells == ["all"] else args.cells
    started = time.time()

    for name in names:
        spec = CELLS[name]
        t0 = time.time()
        print(f"\n=== {name}: {spec} tuning={args.tuning} seeds={args.seeds} ===",
              flush=True)
        Zo, _, prompt_ids, source = P.load_cell(spec["dataset"], spec["encoder"])
        Z, y = P.orient(Zo, seed=SEED_BASE)
        print(f"    loaded {Z.shape}, {len(np.unique(source))} raw sources, "
              f"{len(np.unique(prompt_ids))} prompts  [{time.time()-t0:.0f}s]",
              flush=True)

        # The reference model is not a budgeted arm (Rule B-1), so its ridge is
        # selected once per cell rather than inside every seed.
        ref_splits = P.make_splits(prompt_ids, source, seed=SEED_BASE)
        rsub = ref_splits.ref
        if len(rsub) > REF_MAX:
            rsub = rsub[np.random.RandomState(0).choice(len(rsub), REF_MAX,
                                                        replace=False)]
        cut = len(rsub) * 3 // 4
        C_ref, ref_rec = P.select_C(Z, y, prompt_ids, rsub[:cut], rsub[cut:],
                                    mode="task_tuned", score=args.score)
        print(f"    reference ridge C_ref = {C_ref}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

        seeds = P.seed_schedule(args.seeds, SEED_BASE)
        per_seed = []
        if args.workers > 1:
            import multiprocessing as mp
            ctx = mp.get_context("fork")   # copy-on-write shares Z
            with ctx.Pool(args.workers) as pool:
                jobs = [pool.apply_async(
                    run_seed, (Z, y, prompt_ids, source, spec["T"], s,
                               args.tuning, args.common_C, C_ref, args.score))
                    for s in seeds]
                for j, s in zip(jobs, seeds):
                    per_seed.append(j.get())
                    print(f"    seed {s} done ({len(per_seed)}/{len(seeds)})",
                          flush=True)
        else:
            for s in seeds:
                per_seed.append(run_seed(Z, y, prompt_ids, source,
                                         spec["T"], s, args.tuning,
                                         args.common_C, C_ref, args.score))
                print(f"    seed {s} done", flush=True)

        summ = summarise(per_seed)
        acc = summ.get("pairwise_acc", {})
        if acc:
            print(f"    total {100*acc['total']['mean']:+.2f}pp  "
                  f"alloc {100*acc['E_alloc']['mean']:+.2f}pp "
                  f"({100*acc['share_alloc']:.0f}%)  "
                  f"select {100*acc['E_select']['mean']:+.2f}pp "
                  f"({100*acc['share_select']:.0f}%)  "
                  f"residual {acc['residual_max']:.1e}", flush=True)

        path = P.write_record(
            run_id="F1", cell={"tag": name, **spec},
            config={"seeds": seeds, "tuning": args.tuning,
                    "common_C": args.common_C, "arms": ARM_LABEL,
                    "seed_base": SEED_BASE, "ref_max": REF_MAX,
                    "min_source_pairs": MIN_SOURCE_PAIRS,
                    "C_ref": float(C_ref), "C_ref_record": ref_rec,
                    "score": args.score},
            per_seed=per_seed, summary=summ,
            script="run_factorial.py", started=t0)
        print(f"    wrote {path.name}  [{time.time()-t0:.0f}s]", flush=True)
        del Z, Zo

    print(f"\nF1 complete in {time.time()-started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
