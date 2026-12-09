"""Tie statistics of HelpSteer3 (nvidia/HelpSteer3, preference subset).

Reports the overall-preference distribution, the tie fraction per domain, the annotator score histogram,
and the bound nu >= (1 + f) / (1 - f) implied by the tie fraction f.

Usage:
    python measure_helpsteer3_ties.py
"""
import json
from datetime import datetime

import numpy as np


LOO_THRESHOLDS = (0.0, 0.5, 1.0)   # |mean of other annotators' scores| <= t


def nu_lower(f):
    return (1 + f) / (1 - f)


def main():
    from datasets import load_dataset
    ds = load_dataset("nvidia/HelpSteer3", "preference")
    rows = [r for split in ("train", "validation") for r in ds[split]]
    pref = np.array([r["overall_preference"] for r in rows])
    domain = np.array([r["domain"] for r in rows])
    n = len(pref)

    out = {"n_total": int(n),
           "pref_hist": {int(v): int((pref == v).sum())
                         for v in sorted(set(pref.tolist()))}}
    f = float((pref == 0).mean())
    out["tie_fraction"] = f
    out["n_ties"] = int((pref == 0).sum())
    out["nu_lower_marginal"] = nu_lower(f)
    print(f"HelpSteer3 preference, train+validation pooled: n={n}")
    print(f"  overall_preference histogram: {out['pref_hist']}")
    print(f"  authentic ties (==0): {out['n_ties']} ({100*f:.2f}%)"
          f"  -> marginal lower bound nu >= {nu_lower(f):.3f}")

    out["per_domain"] = {}
    for d in sorted(set(domain.tolist())):
        m = domain == d
        fd = float((pref[m] == 0).mean())
        out["per_domain"][d] = {"n": int(m.sum()), "n_ties": int((pref[m] == 0).sum()),
                                "tie_fraction": fd, "nu_lower": nu_lower(fd)}
        print(f"  {d:<13} n={m.sum():>6}  ties {100*fd:5.2f}%  "
              f"nu >= {nu_lower(fd):.3f}")

    # individual-annotator scale and the aggregation rule behind the tie label
    ind, held, others_mean = [], [], []
    buckets = {"unanimous": [0, 0], "split_sign": [0, 0], "lt2_annotators": [0, 0]}
    for r in rows:
        scores = [a["score"] for a in r["individual_preference"] or []
                  if a.get("score") is not None]
        ind.extend(scores)
        if len(scores) < 2:
            key = "lt2_annotators"
        else:
            s = np.array(scores, dtype=float)
            key = ("split_sign" if (s > 0).any() and (s < 0).any()
                   else "unanimous")
            tot = s.sum()
            for j in range(len(s)):
                held.append(s[j])
                others_mean.append((tot - s[j]) / (len(s) - 1))
        buckets[key][0] += int(r["overall_preference"] == 0)
        buckets[key][1] += 1
    vals, counts = np.unique(ind, return_counts=True)
    out["individual_score_hist"] = {int(v): int(c) for v, c in zip(vals, counts)}
    out["individual_scale_has_zero"] = bool(0 in vals)
    print(f"\nIndividual annotator scores: {out['individual_score_hist']}")
    print(f"  scale has a zero option: {out['individual_scale_has_zero']}")
    print("\nAggregation rule behind overall_preference == 0:")
    out["aggregation"] = {}
    for k, (t, m) in buckets.items():
        rate = t / m if m else float("nan")
        out["aggregation"][k] = {"n_ties": t, "n": m, "tie_rate": rate}
        print(f"  {k:<15} ties {t:>5}/{m:>6} = {rate:.4f}")

    held, others_mean = np.array(held), np.array(others_mean)
    out["loo"] = {}
    for t in LOO_THRESHOLDS:
        m = np.abs(others_mean) <= t
        fc = float((held[m] == 0).mean())
        out["loo"][str(t)] = {"n": int(m.sum()), "tie_rate": fc}
        print(f"  leave-one-out |others' mean| <= {t:3.1f}: n={m.sum():>6}  "
              f"held-out tie rate {100*fc:.2f}%")

    deterministic = (out["aggregation"]["split_sign"]["tie_rate"] == 1.0
                     and out["aggregation"]["unanimous"]["tie_rate"] == 0.0)
    out["tie_is_deterministic_disagreement_flag"] = deterministic
    out["verdict"] = (
        "HelpSteer3's released tie is a deterministic annotator-disagreement "
        "flag (tie iff the panel splits in sign; no annotator can express a "
        "tie), not a rater tie outcome; a Rao-Kupper nu fitted to it would "
        "measure panel disagreement, not tie propensity. Marginal lower bound "
        f"nu >= {out['nu_lower_marginal']:.3f} from f = {out['tie_fraction']:.4f}."
        if deterministic else
        f"aggregation not deterministic; marginal lower bound "
        f"nu >= {out['nu_lower_marginal']:.3f}")
    print(f"\nVerdict: {out['verdict']}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"results/HS3_TIES_{ts}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
