#!/usr/bin/env python
"""Tie parameters of the UltraFeedback truthfulness axis, overall and per source, with bootstrap intervals.

Usage:
    python source_tie_parameters.py --feats results/uf_ternary_qwen.npy --tag frozen
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_arena55k_ties as A

SPLIT_SEED = A.SPLIT_SEED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--meta", default="results/uf_ternary_qwen_meta.npz")
    ap.add_argument("--split-file", default="results/adapted_truthfulness/split_truthfulness.npz")
    ap.add_argument("--hist-exclude-file", default=None, help="reward-model training prompts (adapted features)")
    ap.add_argument("--hist-max-prompts", type=int, default=8000)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--band", type=float, default=0.1, help="half-width of the peak-support band on the calibrated margin scale")
    args = ap.parse_args()
    t0 = time.time()
    zm = np.load(args.feats, mmap_mode="r"); meta = np.load(args.meta, allow_pickle=True)
    ax = list(meta["aspects"]).index("truthfulness")
    lab = meta["labels"][:, ax].astype(int); pid = meta["prompt_ids"].astype(int); src = meta["source"].astype(str)
    norms = np.empty(len(zm), np.float32)
    for a in range(0, len(zm), 50_000):
        norms[a:a + 50_000] = np.linalg.norm(np.asarray(zm[a:a + 50_000]), axis=1)
    finite = np.isfinite(norms); med = float(np.median(norms[finite & (norms > 0)]))
    keep = (lab != 9) & finite & (norms > 0.01 * med)
    idx = np.where(keep)[0]
    z = np.ascontiguousarray(zm[idx]); del zm
    y = lab[idx].copy(); ph = pid[idx].astype(str); sk = src[idx]
    flip = np.random.RandomState(SPLIT_SEED + 7).rand(len(z)) < 0.5
    z[flip] *= -1; y[flip] *= -1
    sf = np.load(args.split_file, allow_pickle=True)
    smap = {str(int(p)): str(s) for p, s in zip(sf["pid"], sf["part"])}
    part = np.array([smap.get(g, "drop") for g in ph])
    hist, pool, test = (np.where(part == s)[0] for s in ("hist", "pool", "test"))
    if args.hist_exclude_file:
        ex = np.load(args.hist_exclude_file).astype(int).astype(str)
        hist = hist[~np.isin(ph[hist], ex)]
    if args.hist_max_prompts:
        hp = np.unique(ph[hist]); hp = hp[np.random.RandomState(SPLIT_SEED + 1).permutation(len(hp))[:args.hist_max_prompts]]
        hist = hist[np.isin(ph[hist], hp)]
    print(f"kept {len(z)} rows; hist {len(hist)} pool {len(pool)} test {len(test)} [{time.time()-t0:.0f}s]", flush=True)
    model = "rk"
    picks, grid, _, _ = A.select_C(z[hist], y[hist], ph[hist], 0, model)
    C = picks["ll"]
    xi, _capped = A.oof_margins(z[hist], y[hist], ph[hist], C, 0)  # cross-fitted raw margins on the history rows
    s_all, nu_all = A.fit_scale_nu(xi, y[hist], model)
    print(f"C {C:g}; overall nu_hat {nu_all:.3f} (s {s_all:.3f}) [{time.time()-t0:.0f}s]", flush=True)
    rng = np.random.RandomState(1)
    ph_h = ph[hist]; up = np.unique(ph_h)
    # overall bootstrap over prompts
    nus = []
    grp = {p: np.where(ph_h == p)[0] for p in up}
    for b in range(args.boot):
        samp = up[rng.randint(0, len(up), len(up))]
        rows = np.concatenate([grp[p] for p in samp])
        _, nu_b = A.fit_scale_nu(xi[rows], y[hist][rows], model); nus.append(nu_b)
    nus = np.array(nus)
    out = {"tag": args.tag, "feats": args.feats, "C": float(C), "n_hist": int(len(hist)), "n_pool": int(len(pool)), "n_test": int(len(test)),
           "nu_hat": float(nu_all), "s_hat": float(s_all), "nu_boot_ci95": [float(np.percentile(nus, 2.5)), float(np.percentile(nus, 97.5))],
           "nu_lcl_above_3": bool(np.percentile(nus, 2.5) > 3.0), "xi_star": float(A.xi_star(nu_all)) if nu_all > 3 else None,
           "sources": {}}
    print(f"overall nu 95% CI {out['nu_boot_ci95']}; LCL > 3: {out['nu_lcl_above_3']}", flush=True)
    # per-source: nu_k on that source's history rows, bootstrap over its prompts; support in history/pool/test; peak support in the pool
    th_full, _cap = A.fit_dir(z[hist], y[hist], C)
    xi_pool = s_all * (z[pool] @ th_full)
    for k in np.unique(sk):
        hk = np.where(sk[hist] == k)[0]
        n_h, n_p, n_t = int(len(hk)), int((sk[pool] == k).sum()), int((sk[test] == k).sum())
        rec = {"n_hist": n_h, "n_pool": n_p, "n_test": n_t, "tie_frac_hist": float((y[hist][hk] == 0).mean()) if n_h else None}
        if n_h >= 300 and len(np.unique(y[hist][hk])) == 3:
            s_k, nu_k = A.fit_scale_nu(xi[hk], y[hist][hk], model)
            upk = np.unique(ph_h[hk]); grpk = {p: hk[ph_h[hk] == p] for p in upk}
            nk = []
            for b in range(args.boot):
                samp = upk[rng.randint(0, len(upk), len(upk))]
                rows = np.concatenate([grpk[p] for p in samp])
                nk.append(A.fit_scale_nu(xi[rows], y[hist][rows], model)[1])
            nk = np.array(nk)
            rec.update(nu_k=float(nu_k), s_k=float(s_k), nu_k_ci95=[float(np.percentile(nk, 2.5)), float(np.percentile(nk, 97.5))],
                       above_3=bool(nu_k > 3), lcl_above_3=bool(np.percentile(nk, 2.5) > 3))
            if nu_k > 3:
                xs = A.xi_star(nu_k); m = sk[pool] == k
                rec.update(xi_star_k=float(xs), pool_rows_near_peak_k=int((np.abs(np.abs(xi_pool[m]) - xs) <= args.band).sum()),
                           pool_rows_near_zero_k=int((np.abs(xi_pool[m]) <= args.band).sum()))
        out["sources"][str(k)] = rec
        print(f"  {k:18s} hist {n_h:6d} pool {n_p:6d} test {n_t:6d} tie {rec['tie_frac_hist'] if rec['tie_frac_hist'] is None else round(rec['tie_frac_hist'], 3)} "
              f"nu_k {rec.get('nu_k')} CI {rec.get('nu_k_ci95')} peak-support {rec.get('pool_rows_near_peak_k')}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs("results/adapted_truthfulness", exist_ok=True)
    json.dump(out, open(f"results/adapted_truthfulness/gate_sources_{args.tag}.json", "w"), indent=1)
    print("wrote", f"results/adapted_truthfulness/gate_sources_{args.tag}.json", flush=True)


if __name__ == "__main__":
    main()
