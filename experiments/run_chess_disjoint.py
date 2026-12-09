"""Tie-aware pair selection on chess with nu estimated on earlier games.

nu is estimated on games before a cutoff date; pairs are acquired and tested on later games.
Selectors: uniform, zero-margin band, peak band with the pilot's nu, peak band with the historical nu.

Usage:
    python run_chess_disjoint.py --cutoff 2019-01-01 --Ts 2000 5000 10000 --seeds 10
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import chess_analysis_subset as CX  # noqa: E402
import protocol as P  # noqa: E402


def load_with_dates():
    """Same parquet and cleaning as CX.load_chess_data, plus the date column."""
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    local = hf_hub_download(repo_id=CX.REPO_ID, filename=CX.PARQUET_REL,
                            repo_type="dataset",
                            cache_dir=os.environ["HF_DATASETS_CACHE"])
    df = pq.read_table(local, columns=["white_player", "black_player",
                                       "result", "date"]).to_pandas()
    df = df.dropna(subset=["white_player", "black_player", "date"]).copy()
    df = df[df["result"].isin(["1-0", "0-1", "1/2-1/2", "½-½"])].copy()
    df.loc[df["result"] == "½-½", "result"] = "1/2-1/2"
    df = df[df["white_player"] != df["black_player"]].copy()
    return df.reset_index(drop=True)


def tau_rk(nu: float, xi: np.ndarray) -> np.ndarray:
    t = np.exp(xi)
    D = (nu + t) * (1 + nu * t)
    return nu**2 * t * (nu * (nu**2 + 3) * (t**2 + 1)
                        + 2 * (3 * nu**2 + 1) * t) / ((nu**2 - 1) * D**2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2019-01-01")
    ap.add_argument("--Ts", nargs="+", type=int, default=[2000, 5000, 10000])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-players", type=int, default=200)
    ap.add_argument("--k-min", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()

    df = load_with_dates()
    hist = df[df["date"] < args.cutoff]
    pres = df[df["date"] >= args.cutoff]
    print(f"history {len(hist)} games (< {args.cutoff}); present {len(pres)}",
          flush=True)

    # --- historical nu: joint RK MLE on the filtered history ----------------
    hsub, hplayers, ha, hb, hy = CX.filter_topN_kmin(hist, args.n_players,
                                                     args.k_min)
    th_h, nu_hist, st_h = CX.fit_rk_mle(ha, hb, hy, len(hplayers),
                                        return_status=True)
    xi_star_hist = CX.xi_peak(nu_hist)
    sd_h = float(np.std(th_h[1:]))
    xi_draws = np.random.default_rng(0).normal(0, sd_h * np.sqrt(2), 500_000)
    J_tot = float(np.mean(tau_rk(nu_hist, xi_draws))) * len(hsub)
    print(f"nu_hist {nu_hist:.4f} (converged {st_h['success']}), "
          f"xi* {xi_star_hist:.4f}, J_tot(history) {J_tot:.0f} "
          f"from {len(hsub)} games / {len(hplayers)} players", flush=True)

    # --- present-day pool ----------------------------------------------------
    psub, players, a_idx, b_idx, y = CX.filter_topN_kmin(pres, args.n_players,
                                                         args.k_min)
    print(f"present filtered: {len(psub)} games / {len(players)} players",
          flush=True)

    # --- register the frozen-historical-nu selector --------------------------
    def select_peak_hist(train_idx, T, seed, pilot_idx, theta_pilot, nu_pilot,
                         a_train, b_train, n_players):
        # identical machinery, nu replaced by the temporally disjoint estimate
        return CX.select_peak_aware(train_idx, T, seed, pilot_idx, theta_pilot,
                                    nu_hist, a_train, b_train, n_players)
    CX.SELECTORS["peak_hist"] = select_peak_hist
    names = ["passive", "margin_twophase", "peak_aware", "peak_hist"]

    rows = []
    for T in args.Ts:
        for seed in range(args.seeds):
            r = CX.run_config(a_idx, b_idx, y, len(players), T=T, seed=seed,
                              selectors_to_run=names)
            n2 = r["T_effective"] - r["n_pilot"]
            r["J_hist_per_pair"] = J_tot / max(n2, 1)
            rows.append(r)
        print(f"  T={T}: {args.seeds} seeds", flush=True)

    summ = {"nu_hist": float(nu_hist), "xi_star_hist": float(xi_star_hist),
            "J_tot_hist": J_tot, "cutoff": args.cutoff,
            "n_history": int(len(hsub)), "n_present": int(len(psub)),
            "by_T": {}}
    for T in args.Ts:
        sub = [r for r in rows if r["T"] == T]
        base = np.array([r["per_selector"]["margin_twophase"]["outcome_acc"]
                         for r in sub])
        cell = {"J_hist_per_pair": float(np.mean([r["J_hist_per_pair"] for r in sub])),
                "nu_pilot_mean": float(np.mean([r["pilot"]["nu_hat"] for r in sub]))}
        for n in names:
            acc = np.array([r["per_selector"][n]["outcome_acc"] for r in sub])
            dec = np.array([r["per_selector"][n]["decisive_pacc"] for r in sub])
            ll = np.array([r["per_selector"][n]["log_loss"] for r in sub])
            cell[n] = {"outcome_acc": float(acc.mean()),
                       "decisive_pacc": float(dec.mean()),
                       "log_loss": float(ll.mean()),
                       "vs_margin": P.paired_t(acc - base),
                       "vs_margin_decisive": P.paired_t(
                           dec - np.array([r["per_selector"]["margin_twophase"]
                                           ["decisive_pacc"] for r in sub]))}
        summ["by_T"][str(T)] = cell
        pa, ph = cell["peak_aware"], cell["peak_hist"]
        print(f"T={T} (J_hist/pair {cell['J_hist_per_pair']:.1f}, "
              f"nu_pilot {cell['nu_pilot_mean']:.2f}): "
              f"margin {cell['margin_twophase']['outcome_acc']:.4f} | "
              f"peak_pilot {100*pa['vs_margin']['mean']:+.2f}pp "
              f"(p={pa['vs_margin']['p']:.3g}) | "
              f"peak_hist {100*ph['vs_margin']['mean']:+.2f}pp "
              f"(p={ph['vs_margin']['p']:.3g})", flush=True)

    path = P.write_record("CH1", {"tag": "chess_disjoint"},
                          {"cutoff": args.cutoff, "Ts": args.Ts,
                           "seeds": args.seeds, "n_players": args.n_players,
                           "k_min": args.k_min},
                          rows, summ, "run_chess_disjoint.py", t0)
    print(f"wrote {path.name}  [{time.time()-t0:.0f}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
