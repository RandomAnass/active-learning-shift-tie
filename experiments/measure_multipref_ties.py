"""Tie statistics of MultiPref (allenai/multipref) per axis.

Reports the tie fraction, the tie rate of same-generator pairs converted to nu by P(tie | xi = 0) =
(nu - 1)/(nu + 1) with a clustered bootstrap interval, and a Rao-Kupper fit with generator strengths.

Usage:
    python measure_multipref_ties.py
"""
import json
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np


AXES = ("overall_pref", "helpful_pref", "truthful_pref", "harmless_pref")
N_BOOT = 2000
BOOT_SEED = 0


def nu_of(f):
    return (1 + f) / (1 - f)


def main():
    from datasets import load_dataset
    from scipy.optimize import minimize_scalar
    ds = load_dataset("allenai/multipref")["train"]
    rows = list(ds)
    n_pairs = len(rows)
    same = [r for r in rows if r["model_a"] == r["model_b"]]
    out = {"n_pairs": n_pairs, "n_prompts": len({r["prompt_id"] for r in rows}),
           "n_same_model_pairs": len(same), "axes": {}}
    print(f"MultiPref: {n_pairs} pairs, {out['n_prompts']} prompts, "
          f"{len(same)} same-model pairs")

    def annotations(r):
        return r["normal_worker_annotations"] + r["expert_worker_annotations"]

    rng = np.random.RandomState(BOOT_SEED)
    for ax in AXES:
        rec = {}
        cnt = Counter(a[ax] for r in rows for a in annotations(r))
        n_ann = sum(cnt.values())
        rec["outcome_hist"] = dict(cnt)
        rec["options_include_explicit_tie"] = "Tie" in cnt
        rec["tie_fraction_all"] = cnt["Tie"] / n_ann

        # same-generator slab with comparison-clustered bootstrap
        per_pair = [[int(a[ax] == "Tie") for a in annotations(r)] for r in same]
        flat = [v for p in per_pair for v in p]
        f_slab = float(np.mean(flat))
        boots = []
        for _ in range(N_BOOT):
            idx = rng.randint(0, len(per_pair), len(per_pair))
            b = [v for i in idx for v in per_pair[i]]
            boots.append(np.mean(b))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rec["slab"] = {"tie_rate": f_slab, "ci95": [float(lo), float(hi)],
                       "nu_hat": nu_of(f_slab),
                       "nu_ci95": [nu_of(lo), nu_of(hi)],
                       "n_annotations": len(flat)}

        # generator-identity RK MLE over all annotations
        wins, plays = defaultdict(float), defaultdict(int)
        obs = []          # (u_a - u_b filled later, outcome in {+1,-1,0})
        for r in rows:
            for a in annotations(r):
                v = a[ax]
                o = 0 if v == "Tie" else (+1 if v.startswith("A") else -1)
                obs.append((r["model_a"], r["model_b"], o))
                wins[r["model_a"]] += (o == 1) + 0.5 * (o == 0)
                wins[r["model_b"]] += (o == -1) + 0.5 * (o == 0)
                plays[r["model_a"]] += 1
                plays[r["model_b"]] += 1
        score = {m: wins[m] / plays[m] for m in plays}

        def logit(p, eps=1e-6):
            return float(np.log((p + eps) / (1 - p + eps)))

        u = np.array([logit(score[a]) - logit(score[b]) for a, b, _ in obs])
        o = np.array([x[2] for x in obs])

        def nll(nu):
            if nu < 1.0001:
                return 1e12
            denom = np.exp(u) + np.exp(-u) + nu - 1
            pa = np.clip(np.exp(u) / denom, 1e-12, 1)
            pb = np.clip(np.exp(-u) / denom, 1e-12, 1)
            pt = np.clip((nu - 1) / denom, 1e-12, 1)
            return -(np.log(pa[o == 1]).sum() + np.log(pb[o == -1]).sum()
                     + np.log(pt[o == 0]).sum())

        res = minimize_scalar(nll, bounds=(1.0001, 500.0), method="bounded",
                              options={"xatol": 1e-6})
        rec["generator_mle_nu"] = float(res.x)
        rec["regime"] = ("split peaks (nu > 3)"
                         if min(rec["slab"]["nu_hat"], res.x) > 3
                         else "zero-centered (nu < 3)"
                         if max(rec["slab"]["nu_hat"], res.x) < 3
                         else "straddles nu = 3 across estimators")
        out["axes"][ax] = rec
        print(f"{ax:<14} ties(all) {100*rec['tie_fraction_all']:5.2f}%  "
              f"slab {100*f_slab:5.2f}% [{100*lo:.2f},{100*hi:.2f}] "
              f"nu {rec['slab']['nu_hat']:6.2f} [{nu_of(lo):.2f},{nu_of(hi):.2f}]  "
              f"MLE nu {res.x:6.2f}  -> {rec['regime']}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"results/MULTIPREF_TIES_{ts}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
