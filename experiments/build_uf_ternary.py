#!/usr/bin/env python
"""Ternary (better / tie / worse) UltraFeedback pairs for each GPT-4 aspect, on the cached Qwen features.

Matches the cached pairs to their completions, attaches the four aspect ratings, and adds the pairs the cache
omits (equal overall score) from differences of cached rows within a prompt.

Outputs:
    results/uf_ternary_qwen.npy        pair differences
    results/uf_ternary_qwen_meta.npz   ternary labels per aspect, score gap, prompt ids, sources

Usage:
    python build_uf_ternary.py
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict, deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ASPECTS = ("instruction_following", "honesty", "truthfulness", "helpfulness")
MAX_PAIRS_PER_PROMPT = 5


def rating(c, asp):
    try:
        r = c["annotations"][asp]["Rating"]
    except Exception:
        return None
    if r in (None, "N/A", "n/a", ""):
        return None
    try:
        return int(float(r))
    except (TypeError, ValueError):
        return None


def raw_index(ds):
    """prompt text -> {response text: (model, overall_score, ratings)}; duplicate prompts merge, first wins."""
    idx = {}
    conflicts = 0
    for example in ds:
        prompt = example["instruction"]; d = idx.setdefault(prompt, {})
        for c in example.get("completions") or []:
            resp = c.get("response"); sc = c.get("overall_score")
            if resp is None or sc is None:
                continue
            try:
                sc = float(sc)
            except (TypeError, ValueError):
                continue
            rec = (c.get("model"), sc, tuple(rating(c, a) for a in ASPECTS))
            if resp in d and d[resp] != rec:
                conflicts += 1
                continue
            d.setdefault(resp, rec)
    return idx, conflicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/openbmb_UltraFeedback_qwen_8ed9161b_features.npz")
    ap.add_argument("--meta", default="data/cache/openbmb_UltraFeedback_qwen_meta.npz")
    ap.add_argument("--out", default="results/uf_ternary_qwen")
    ap.add_argument("--max-prompts", type=int, default=None, help="smoke test: only the first N prompts")
    args = ap.parse_args()
    t0 = time.time()
    import logging
    from datasets import load_dataset
    from config import get_full_config
    import data_loader as dl
    log = logging.getLogger("build_uf_ternary"); logging.basicConfig(level=logging.INFO)
    cfg = get_full_config(); cfg.data.name = "openbmb/UltraFeedback"
    pairs, pid_loader = dl.load_dataset_pairs(cfg.data, log)      # the exact cache construction
    pid_loader = np.asarray(pid_loader)
    ds = load_dataset("openbmb/UltraFeedback", split="train")
    idx, conflicts = raw_index(ds)
    print(f"loader: {len(pairs)} pairs / {len(np.unique(pid_loader))} prompts; raw index {len(idx)} prompts, "
          f"{conflicts} conflicting duplicate completions  [{time.time()-t0:.0f}s]", flush=True)

    meta = np.load(args.meta, allow_pickle=True)
    sk = meta["strat_key_json"]; arr = json.loads(sk.item() if sk.ndim == 0 else str(sk))
    mpid = np.asarray(meta["prompt_ids"])
    report = {"n_cached_meta": int(len(arr)), "n_loader_pairs": int(len(pairs)), "raw_conflicts": int(conflicts)}
    assert len(arr) == len(pairs), (len(arr), len(pairs))
    bad = 0
    for k, (p, a) in enumerate(zip(pairs, arr)):
        skk = p["strat_key"]
        if int(mpid[k]) != int(pid_loader[k]) or abs(float(a["score_w"]) - float(skk["score_w"])) > 1e-9 \
           or abs(float(a["score_l"]) - float(skk["score_l"])) > 1e-9 or str(a.get("source")) != str(skk.get("source")):
            bad += 1
            if bad <= 5:
                print("MISMATCH", k, skk, a)
    report["alignment_mismatches"] = bad
    assert bad == 0, f"{bad} cached pairs do not align with the loader replay"
    print("alignment: every cached pair matches the meta side-car (pid, score_w, score_l, source)", flush=True)

    Zc = np.load(args.features)["Z"]
    assert len(Zc) == len(pairs), (len(Zc), len(pairs))
    d = Zc.shape[1]
    # group cached rows by prompt text; nodes are response texts
    by_prompt = defaultdict(list)
    for row, p in enumerate(pairs):
        by_prompt[p["prompt"]].append(row)
    prompt_pid = {p["prompt"]: int(pid_loader[row]) for row, p in enumerate(pairs)}
    prompts = list(by_prompt)
    if args.max_prompts:
        prompts = prompts[:args.max_prompts]

    out_rows, out_meta = [], []
    stats = dict(pairs_total=0, pairs_cached=0, pairs_reconstructed=0, pairs_dropped_no_score=0,
                 prompts=0, missing_rating_lookup=0, cached_self_loops=0, cached_gap_mismatch=0,
                 roundtrip_checked=0, roundtrip_skipped_zero=0)
    roundtrip_rel = []
    row_norms = np.linalg.norm(Zc[np.random.RandomState(0).choice(len(Zc), 20000, replace=False)], axis=1)
    med_norm = float(np.median(row_norms[row_norms > 0]))
    for prompt in prompts:
        comp = idx.get(prompt, {})
        rows_here = by_prompt[prompt]
        texts = list(comp.keys())
        # add any cached response text missing from the raw index (should not happen)
        for row in rows_here:
            for t in (pairs[row]["response_w"], pairs[row]["response_l"]):
                if t not in comp:
                    stats["missing_rating_lookup"] += 1; comp[t] = (None, None, (None,) * len(ASPECTS)); texts.append(t)
        tid = {t: i for i, t in enumerate(texts)}
        n = len(texts)
        adj = defaultdict(list); cached_set = {}
        for row in rows_here:
            i, j = tid[pairs[row]["response_w"]], tid[pairs[row]["response_l"]]
            if i == j:                       # identical response texts with different scores: no edge
                stats["cached_self_loops"] += 1; continue
            adj[i].append((j, row, +1)); adj[j].append((i, row, -1)); cached_set[(i, j)] = row
        pot = {}
        for root in range(n):
            if root in pot or root not in adj:
                continue
            pot[root] = np.zeros(d, np.float64); q = deque([root])
            while q:
                u = q.popleft()
                for v, row, sgn in adj[u]:
                    if v in pot:
                        continue
                    pot[v] = pot[u] - Zc[row].astype(np.float64) if sgn == +1 else pot[u] + Zc[row].astype(np.float64)
                    q.append(v)
        stats["prompts"] += 1
        pid = prompt_pid[prompt]
        prompt_bad = False
        for (i, j), crow in cached_set.items():
            if i in pot and j in pot:
                zc = Zc[crow]; zn = float(np.linalg.norm(zc))
                if zn > 1e-3 * med_norm and float(np.linalg.norm((pot[i] - pot[j]).astype(np.float32) - zc) / zn) > 1e-2:
                    prompt_bad = True
        if prompt_bad:
            stats["prompts_inconsistent"] = stats.get("prompts_inconsistent", 0) + 1
        # order nodes by overall score (desc) so the first member of a pair has the higher score
        order = sorted(range(n), key=lambda k: -(comp[texts[k]][1] if comp[texts[k]][1] is not None else -1e9))
        for ia in range(n):
            for ib in range(ia + 1, n):
                a, b = order[ia], order[ib]
                stats["pairs_total"] += 1
                sa, sb = comp[texts[a]][1], comp[texts[b]][1]
                if sa is None or sb is None:
                    stats["pairs_dropped_no_score"] += 1; continue
                gap = sa - sb
                labels = []
                for ax in range(len(ASPECTS)):
                    ra, rb = comp[texts[a]][2][ax], comp[texts[b]][2][ax]
                    labels.append(9 if (ra is None or rb is None) else (1 if ra > rb else (-1 if ra < rb else 0)))
                if (a, b) in cached_set or (b, a) in cached_set:
                    crow = cached_set.get((a, b)); sgn = 1
                    if crow is None:
                        crow = cached_set[(b, a)]; sgn = -1
                    z = sgn * Zc[crow]; flag = 1; stats["pairs_cached"] += 1
                    skk = pairs[crow]["strat_key"]
                    if abs(abs(gap) - abs(float(skk["score_w"]) - float(skk["score_l"]))) > 1e-9:
                        stats["cached_gap_mismatch"] += 1
                    if a in pot and b in pot:
                        zr = (pot[a] - pot[b]).astype(np.float32); zn = float(np.linalg.norm(z))
                        if zn > 1e-3 * med_norm:
                            roundtrip_rel.append(float(np.linalg.norm(zr - z) / zn)); stats["roundtrip_checked"] += 1
                        else:
                            stats["roundtrip_skipped_zero"] += 1
                elif a in pot and b in pot and not prompt_bad:
                    z = pot[a] - pot[b]; flag = 2; stats["pairs_reconstructed"] += 1
                elif a in pot and b in pot:
                    stats["pairs_skipped_inconsistent_prompt"] = stats.get("pairs_skipped_inconsistent_prompt", 0) + 1; continue
                else:
                    stats["pairs_dropped_disconnected"] += 1; continue
                out_rows.append(z.astype(np.float32))
                src_row = pairs[crow]["strat_key"].get("source") if flag == 1 else pairs[rows_here[0]]["strat_key"].get("source")
                out_meta.append((pid, gap, flag, labels, str(comp[texts[a]][0]), str(comp[texts[b]][0]), src_row))
    Z = np.stack(out_rows); del out_rows
    pid_arr = np.array([m[0] for m in out_meta], np.int64)
    gap_arr = np.array([m[1] for m in out_meta], np.float32)
    flag_arr = np.array([m[2] for m in out_meta], np.int8)
    lab = np.array([m[3] for m in out_meta], np.int8)
    models = np.array([[m[4], m[5]] for m in out_meta])
    src_arr = np.array([str(m[6]) for m in out_meta])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.save(args.out + ".npy", Z)
    np.savez_compressed(args.out + "_meta.npz", prompt_ids=pid_arr, overall_gap=gap_arr, flag=flag_arr,
                        labels=lab, aspects=np.array(ASPECTS), source=src_arr, models=models)
    for ax, name in enumerate(ASPECTS):
        l = lab[:, ax]; ok = l != 9
        stats[f"{name}_tie_rate"] = float((l[ok] == 0).mean()); stats[f"{name}_missing"] = int((~ok).sum())
        near = ok & (np.abs(gap_arr) <= 0.5)
        p = float((l[near] == 0).mean()); stats[f"{name}_tie_rate_gap_le_0.5"] = p
        stats[f"{name}_nu_slab_proxy"] = float((1 + p) / (1 - p))
    stats.update(report); stats["n_rows"] = int(len(Z)); stats["dim"] = int(d)
    stats["n_prompts_out"] = int(len(np.unique(pid_arr)))
    stats["cached_rows_not_emitted"] = int(report["n_cached_meta"] - stats["pairs_cached"])
    if roundtrip_rel:
        stats["roundtrip_rel_percentiles_50_90_99_100"] = [float(v) for v in np.percentile(roundtrip_rel, [50, 90, 99, 100])]
    stats["median_row_norm"] = med_norm
    stats["zero_rows"] = int((np.linalg.norm(Z, axis=1) <= 1e-6).sum())
    stats["rows_below_1pct_median_norm"] = int((np.linalg.norm(Z, axis=1) <= 0.01 * med_norm).sum())
    for ax, name in enumerate(ASPECTS):
        for fl, nm in ((1, "cached"), (2, "reconstructed")):
            l = lab[flag_arr == fl, ax]; ok = l != 9
            stats[f"{name}_tie_rate_{nm}"] = float((l[ok] == 0).mean()) if ok.any() else None
    stats["seconds"] = round(time.time() - t0, 1)
    with open(args.out + "_report.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
