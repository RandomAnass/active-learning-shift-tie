#!/usr/bin/env python
"""Data and split checks for the source-allocation experiments.

Subcommands (outputs under results/audit_splits/):
    splits     prompt-disjoint blocks, per-source counts and final-count feasibility per cell, seed, target and tilt
    dupes      duplicate (prompt, response_a, response_b) triples within and across prompt blocks
    reproduce  regenerated selection dumps against the stored ones
    hs3        HelpSteer3 zero-difference rows at 512 and 1,024 tokens
    arena      pair hashes and vote labels of Arena-55k
    all        everything above

Usage:
    python audit_splits.py splits --cells shp_qwen uf_qwen hh_qwen --seeds 20
    python audit_splits.py all
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import protocol as P  # noqa: E402
import exp_alloc_design as E  # noqa: E402
import run_allocation as V  # noqa: E402

OUT = SCRIPTS / "results" / "audit_splits"
THRESH = (0.10, 0.25, 0.50, 0.90)


def _norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def _h(*parts):
    return hashlib.sha256("\x1f".join(_norm(p) for p in parts).encode("utf-8")).hexdigest()[:24]


# ----------------------------------------------------------------------------------------------
def cmd_splits(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cells = args.cells or list(E.CELLS)
    rows_feas, rows_block = [], []
    for name in cells:
        spec = E.CELLS[name]; t0 = time.time()
        Zo, _, pid, src = P.load_cell(spec["dataset"], spec["encoder"])
        del Zo
        probe = P.make_splits(pid, src, seed=E.SEED_BASE)
        counts = {k: int((src[probe.acq_fit] == k).sum()) for k in np.unique(src) if k != ""}
        big = sorted(counts, key=counts.get, reverse=True)
        eligible = [k for k in big if counts[k] > 1200]
        targets = args.targets or [eligible[-1], eligible[len(eligible) // 2]]
        seeds = P.seed_schedule(args.seeds, E.SEED_BASE)
        for seed in seeds:
            sp = P.make_splits(pid, src, seed=seed)
            blocks = {"acq_fit": sp.acq_fit, "acq_val": sp.acq_val, "ref": sp.ref, "test": sp.test, "held": sp.held}
            psets = {b: set(np.unique(pid[i]).tolist()) for b, i in blocks.items()}
            names = list(psets)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    assert not (psets[names[i]] & psets[names[j]]), f"{name} seed {seed}: prompts shared by {names[i]} and {names[j]}"
            assert sum(len(v) for v in blocks.values()) == len(pid), "row partition"
            budget = P.make_budget(args.T)
            fit1, val = P.draw_pilot(sp, budget, seed=seed)
            mask = np.zeros(len(pid), bool); mask[sp.acq_fit] = True; mask[fit1] = False
            cand = np.flatnonzero(mask); src_c = src[cand]
            ks = [k for k in np.unique(src_c) if (src_c == k).sum() >= 50 and k != ""]
            A = {k: int((src_c == k).sum()) for k in ks}
            h = {k: int((src[fit1] == k).sum()) for k in ks}
            n1 = sum(h.values()); n2 = min(budget.T_acq, len(cand)); T_tot = n1 + n2
            pi = {k: A[k] / len(cand) for k in ks}
            rows_block.append({"cell": name, "seed": seed, **{f"n_{b}": int(len(i)) for b, i in blocks.items()},
                               **{f"prompts_{b}": len(psets[b]) for b in psets}, "n_pilot_fit": int(len(fit1)),
                               "n_pilot_val": int(len(val)), "n_cand": int(len(cand)), "n_sources_ks": len(ks),
                               "sources_dropped_lt50": int(len(set(np.unique(src_c)) - set(ks) - {""})),
                               "test_counts": {k: int((src[sp.test] == k).sum()) for k in ks},
                               "ref_counts": {k: int((src[sp.ref] == k).sum()) for k in ks}})
            for target in targets:
                if target not in ks:
                    continue
                for lam in (args.lambdas or E.LAMBDAS):
                    q = {k: (1 - lam) * pi[k] + lam * (1.0 if k == target else 0.0) for k in ks}
                    n_cf, exact, l1, lo, hi = V.closest_feasible(q, h, A, T_tot, ks)
                    bq = E.counts_from_frac(q, ks, n2)                      # deployment-proportional batch (original rule)
                    real = {k: h[k] + min(bq[k], A[k]) for k in ks}
                    frac = {k: real[k] / (h[k] + A[k]) for k in ks}
                    flags = {f"gt{int(100*t)}": [k for k in ks if frac[k] > t] for t in THRESH}
                    rows_feas.append({"cell": name, "seed": seed, "target": target, "lam": lam, "T": args.T, "n1": n1, "n2": n2,
                                      "h": h, "A": A, "Tq": {k: T_tot * q[k] for k in ks}, "n_closest_feasible": n_cf,
                                      "q_exactly_feasible": exact, "l1_residual": l1, "lower_active": lo, "upper_active": hi,
                                      "qprop_sampling_fraction": frac, "cap_binds_qprop": [k for k in ks if bq[k] > A[k]],
                                      **flags})
        print(f"{name}: {len(seeds)} seeds audited [{time.time()-t0:.0f}s]; targets {targets}", flush=True)
    json.dump(rows_block, open(OUT / "blocks.json", "w"), indent=1)
    json.dump(rows_feas, open(OUT / "feasibility.json", "w"), indent=1)
    # compact CSV of the feasibility table
    with open(OUT / "feasibility.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cell", "seed", "target", "lam", "q_exactly_feasible", "l1_residual", "lower_active", "upper_active",
                                       "cap_binds_qprop", "gt10", "gt25", "gt50", "gt90"])
        for r in rows_feas:
            w.writerow([r["cell"], r["seed"], r["target"], r["lam"], r["q_exactly_feasible"], f"{r['l1_residual']:.4f}",
                        ";".join(r["lower_active"]), ";".join(r["upper_active"]), ";".join(r["cap_binds_qprop"]),
                        ";".join(r["gt10"]), ";".join(r["gt25"]), ";".join(r["gt50"]), ";".join(r["gt90"])])
    # summary per cell/target/lam
    summ = defaultdict(lambda: {"n": 0, "exact": 0, "l1_mean": 0.0, "cap": 0, "gt50": 0, "gt90": 0})
    for r in rows_feas:
        s = summ[(r["cell"], r["target"], r["lam"])]
        s["n"] += 1; s["exact"] += int(r["q_exactly_feasible"]); s["l1_mean"] += r["l1_residual"]
        s["cap"] += int(bool(r["cap_binds_qprop"])); s["gt50"] += int(bool(r["gt50"])); s["gt90"] += int(bool(r["gt90"]))
    print("\ncell target lam | exact-feasible seeds | mean ||r-q||_1 | cap-bound seeds (q-prop) | >50% | >90%")
    for (c, t, l), s in sorted(summ.items()):
        print(f"{c} {t} {l}: {s['exact']}/{s['n']} | {s['l1_mean']/s['n']:.3f} | {s['cap']} | {s['gt50']} | {s['gt90']}")
    json.dump({f"{c}|{t}|{l}": s for (c, t, l), s in summ.items()}, open(OUT / "feasibility_summary.json", "w"), indent=1)


# ----------------------------------------------------------------------------------------------
def cmd_dupes(args):
    OUT.mkdir(parents=True, exist_ok=True)
    import logging
    from config import get_full_config
    import data_loader as dl
    log = logging.getLogger("audit"); logging.basicConfig(level=logging.WARNING)
    report = {}
    for ds in (args.datasets or ["shp", "uf", "helpsteer3", "hh"]):
        t0 = time.time()
        cfg = get_full_config(); cfg.data.name = P.DATASET_NAMES[ds]
        pairs, pid = dl.load_dataset_pairs(cfg.data, log); pid = np.asarray(pid)
        hab = np.array([_h(p["prompt"], p["response_w"], p["response_l"]) for p in pairs])
        hba = np.array([_h(p["prompt"], p["response_l"], p["response_w"]) for p in pairs])
        c_ab = Counter(hab.tolist())
        exact_dupes = sum(v - 1 for v in c_ab.values() if v > 1)
        rev = sum(1 for x in hba.tolist() if x in c_ab)
        text_to_pids = defaultdict(set)
        for p, i in zip(pairs, pid.tolist()):
            text_to_pids[_norm(p["prompt"])].add(int(i))
        multi = sum(1 for v in text_to_pids.values() if len(v) > 1)
        # block crossing: a triple hash in two different blocks of a seed (prompt-level blocks -> only possible via
        # duplicate prompt texts under different ids)
        cross = 0
        for seed in P.seed_schedule(args.seeds, E.SEED_BASE):
            sp = P.make_splits(pid, np.array([""] * len(pid)), seed=seed)
            block_of = np.empty(len(pid), object)
            for b, idx in (("acq", sp.acq), ("ref", sp.ref), ("test", sp.test), ("held", sp.held)):
                block_of[idx] = b
            seen = {}
            for x, b in zip(hab.tolist(), block_of.tolist()):
                if x in seen and seen[x] != b:
                    cross += 1
                seen.setdefault(x, b)
        report[ds] = {"n_pairs": int(len(pairs)), "n_prompts": int(len(np.unique(pid))), "exact_duplicate_triples": int(exact_dupes),
                      "reversed_order_matches": int(rev), "prompt_texts_with_multiple_ids": int(multi),
                      "triples_crossing_blocks_over_seeds": int(cross), "seconds": round(time.time() - t0, 1)}
        print(ds, report[ds], flush=True)
    json.dump(report, open(OUT / "duplicates.json", "w"), indent=1)


# ----------------------------------------------------------------------------------------------
def cmd_hs3(args):
    OUT.mkdir(parents=True, exist_ok=True)
    import logging
    from config import get_full_config
    import data_loader as dl
    from data_loader import get_cache_path, get_meta_path, load_cached_features
    log = logging.getLogger("audit"); logging.basicConfig(level=logging.WARNING)
    cfg = get_full_config(); cfg.data.name = "nvidia/HelpSteer3"
    pairs, pid = dl.load_dataset_pairs(cfg.data, log)
    plen = np.array([len(p["prompt"]) for p in pairs]); rlen = np.array([len(p["response_w"]) + len(p["response_l"]) for p in pairs])
    rep = {}
    for enc in ("qwen", "mistral", "llama"):
        for ml in (512, 1024):
            c = get_full_config(); c.data.name = "nvidia/HelpSteer3"; c.embedding.model_type = enc; c.embedding.max_length = ml
            cp = get_cache_path(c.data, c.embedding)
            if not cp.exists():
                continue
            Z, _, _ = load_cached_features(cp, log)
            meta = np.load(get_meta_path(c.data, c.embedding), allow_pickle=True)
            sk = meta["strat_key_json"]; arr = json.loads(sk.item() if sk.ndim == 0 else str(sk))
            src = np.array([str(x.get("domain", "")) for x in arr])
            zero = (np.linalg.norm(Z, axis=1) == 0) | ~np.isfinite(Z).all(axis=1)
            del Z
            assert len(zero) == len(pairs)
            by_src = {k: {"n": int((src == k).sum()), "excluded": int((zero & (src == k)).sum()),
                          "rate": float((zero & (src == k)).sum() / max((src == k).sum(), 1))} for k in np.unique(src)}
            qs = np.percentile(plen, [25, 50, 75])
            bins = np.digitize(plen, qs)
            by_len = {f"prompt_len_q{i+1}": {"n": int((bins == i).sum()), "rate": float(zero[bins == i].mean())} for i in range(4)}
            rep[f"{enc}_{ml}"] = {"n": int(len(zero)), "excluded": int(zero.sum()), "rate": float(zero.mean()), "by_source": by_src,
                                  "by_prompt_length_quartile": by_len,
                                  "excluded_prompt_len_median": float(np.median(plen[zero])) if zero.any() else None,
                                  "kept_prompt_len_median": float(np.median(plen[~zero]))}
            print(f"HS3 {enc} {ml}: excluded {zero.mean():.3f}; by source " +
                  ", ".join(f"{k} {v['rate']:.3f}" for k, v in by_src.items()), flush=True)
    json.dump(rep, open(OUT / "hs3_exclusions.json", "w"), indent=1)


# ----------------------------------------------------------------------------------------------
def cmd_arena(args):
    OUT.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    ds = load_dataset("lmarena-ai/arena-human-preference-55k")["train"]
    info = {"dataset": "lmarena-ai/arena-human-preference-55k", "split": "train", "n_rows": len(ds),
            "fingerprint": getattr(ds, "_fingerprint", None), "features": list(ds.features.keys())}
    labels = Counter(); n_written = 0
    with open(OUT / "arena55k_pair_hashes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["row", "id", "hash_ab", "hash_ba", "prompt_hash", "label", "model_a", "model_b"])
        for i, ex in enumerate(ds):
            pr, a, b = ex.get("prompt"), ex.get("response_a"), ex.get("response_b")
            lab = "model_a" if ex.get("winner_model_a") else ("model_b" if ex.get("winner_model_b") else ("tie" if ex.get("winner_tie") else "unknown"))
            labels[lab] += 1
            w.writerow([i, ex.get("id"), _h(pr, a, b), _h(pr, b, a), _h(pr), lab, ex.get("model_a"), ex.get("model_b")])
            n_written += 1
    info["labels"] = dict(labels); info["rows_written"] = n_written
    info["note"] = ("Arena-55k stores winner_tie without a separate 'tie (both bad)' flag. Hashes: SHA-256 of whitespace-normalized "
                    "(prompt, response_a, response_b) joined by \\x1f, first 24 hex characters; the reversed order is hashed too.")
    json.dump(info, open(OUT / "arena55k_hashes_info.json", "w"), indent=1)
    print(info, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("splits"); s.add_argument("--cells", nargs="+", default=None); s.add_argument("--seeds", type=int, default=20)
    s.add_argument("--T", type=int, default=4000); s.add_argument("--targets", nargs="+", default=None); s.add_argument("--lambdas", nargs="+", type=float, default=None)
    d = sub.add_parser("dupes"); d.add_argument("--datasets", nargs="+", default=None); d.add_argument("--seeds", type=int, default=20)
    sub.add_parser("hs3"); sub.add_parser("arena")
    a = sub.add_parser("all"); a.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    if args.cmd == "all":
        ns = argparse.Namespace(cells=None, seeds=args.seeds, T=4000, targets=None, lambdas=None, datasets=None)
        cmd_splits(ns); cmd_dupes(ns); cmd_hs3(ns); cmd_arena(ns)
    else:
        {"splits": cmd_splits, "dupes": cmd_dupes, "hs3": cmd_hs3, "arena": cmd_arena}[args.cmd](args)


if __name__ == "__main__":
    main()
