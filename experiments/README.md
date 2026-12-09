# Running the experiments

Run every script from this folder. Scripts read features and metadata from `data/cache/` and write
records to `results/`; every script accepts `--help`. The released records are in `../results/`.

## Requirements

- Python 3.11 and `pip install -r ../requirements.txt`
- a 48 GB GPU for feature extraction and LoRA training; everything else runs on CPU
- about 52 GB of disk for the feature caches

| Data or model | Licence |
|---|---|
| `stanfordnlp/SHP` | see the dataset card |
| `openbmb/UltraFeedback` | MIT |
| `Anthropic/hh-rlhf` | MIT |
| `nvidia/HelpSteer3` | CC-BY-4.0 |
| `lmarena-ai/arena-human-preference-55k` | Apache-2.0 |
| `allenai/multipref` | ODC-BY |
| `openai/webgpt_comparisons` | see the dataset card |
| `Q-bert/Elite-Chess-Games` | see the dataset card |
| `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` | Apache-2.0 |
| `meta-llama/Meta-Llama-3-8B-Instruct` | Llama 3 Community License |

## Features and source metadata

```sh
python build_pref_caches.py --dataset shp --embeddings qwen mistral llama
python build_pref_caches.py --dataset ultrafeedback --embeddings qwen mistral llama
python build_pref_caches.py --dataset helpsteer3 --embeddings qwen mistral llama
python build_pref_caches.py --dataset webgpt --embeddings qwen
python extract_features.py --embeddings qwen mistral llama     # HH-RLHF
python build_hh_subset_sidecar.py
python build_hh_meta.py
python build_uf_ternary.py                                      # UltraFeedback ternary aspect pairs
python extract_arena55k.py --gpu 0
python extract_multipref.py --gpu 0
```

## Experiments

| Records in `results/` | Command |
|---|---|
| `allocation/primary` | `python run_allocation.py --cells shp_qwen uf_qwen hh_qwen --T 4000 --seeds 20 --lambdas 0.5 0.8 1.0 --artifact-root artifacts` |
| `allocation/loss_selected_ridge` | the same with `--lambdas 0.8 --ridge-metric log_loss` |
| `allocation/broad` | `python run_allocation.py --cells shp_mistral shp_llama uf_mistral hs_qwen hs_mistral hs_llama hh_mistral hh_llama --T 4000 --seeds 20 --artifact-root artifacts`, and `--T 1000`, `2000`, `10000` for the Qwen cells |
| `allocation/broad/shared_preference`, `mild_tilt` | `python exp_alloc_design.py --cells shp_qwen --seeds 20 --cref-mode per_seed --synthetic` (or `--lambdas 0.1 0.25`) |
| `allocation/calibration` | `python export_allocation_artifacts.py ...` (see `--help`), then `python calibrate.py` and `python calibrate_count_match.py` |
| `allocation/q_pilot` | `python run_q_pilot.py --cells shp_qwen uf_qwen hh_qwen` |
| `allocation/factorial` | `python run_factorial.py --cells all --seeds 30 --score pairwise_acc` |
| `allocation/target_map` | `python target_map.py --cells shp_qwen uf_qwen shp_mistral uf_mistral` |
| `allocation/scalar_diagnostic` | `python scalar_diagnostic.py --cells shp_qwen --seeds 30` |
| `allocation/fisher_subspaces` | `python measure_subspace_overlap.py` |
| `lora` | `python exp_alloc_design.py --cells shp_qwen --lambdas 1.0 --dump-selections dumps`, then `python lora_alloc_experiment.py --cell shp_qwen --dumps dumps --arms q_prop pool_prop margin design --gpu 0 --out results/lora_shp_qwen.jsonl` (also `uf_qwen`, `hh_qwen`) |
| `joint` | `python run_joint_design.py --seeds 0 1 2 3 4 5 6 7 8 9`; `python schur_diagnostic.py --settings adapted ultrachat ultrachat_mean` |
| `ties/uf_*` | `python run_uf_ties.py --axis truthfulness --hist-max-prompts 8000` (and the other axes); adapted features: `python adapt_truthfulness_encoder.py split`, `train`, `extract`, `build`; per-source fits: `python source_tie_parameters.py --feats <features> --tag <name>` |
| `ties/arena55k` | `python run_arena55k_ties.py` |
| `ties/chess` | `python run_chess_disjoint.py --cutoff 2008-01-01` (and `2019-01-01`); `python chess_analysis_subset.py` |
| `ties/multipref` | `python measure_multipref_ties.py`; `python fit_tie_parameters.py --which all` |
| `ties/helpsteer3` | `python measure_helpsteer3_ties.py` |
| `ties/synthetic` | `python synthetic_rk_study.py --n_seeds 30` |
| `data` | `python audit_splits.py all` |

## Names in the records

| Record key | Name in the paper |
|---|---|
| `q_prop` | deployment-proportional |
| `q_total_cf` | final-count matching (count matching) |
| `pool_iw_realized` | Pool-IW |
| `opt_iw_plugin` | Opt-IW |
| `sandwich_a_u`, `biasvar_u` | sandwich A-optimal, placement-variance |
| `pool_prop` | pool-proportional (unweighted) |
| `design`, `design_orc` | Fisher A-optimal (pilot, reference fit) |
| `margin`, `q_margin` | global margin, q-restricted margin |
| `design_ba`, `design_ba_orc` | placement-aware (pilot, reference fit) |
| `pool_iw`, `pool_iw_sn`, `pool_iw_clip`, `pool_iw_flat` | nominal, self-normalized, clipped and flattened Pool-IW |
| `qhat10`, `qhat30` | deployment sampling with a misestimated `q` |
| `q_total` | compensated mixture |
| `P`, `Q`, `R`, `F` | factorial arms |
| `dep_sample`, `src_iw`, `pair_iw`, `joint_hstar`, `joint_unw` | joint design arms |
| `uniform`, `zero_band`, `off6` / `off_band`, `hist_peak`, `pilot_peak` | uniform, zero margin, off-center band, history peak, pilot peak |

Allocation records hold one row per seed, target and tilt in `per_seed`, with `arms.<arm>.q_acc` and
`arms.<arm>.q_ll`. Tie records hold one row per budget and seed in `results`, with
`runs.<criterion>.arms.<arm>.<calibration>.<metric>`. `lora/runs.csv` keeps one LoRA fit per cell,
target, arm and seed; `lora/repeats.csv` lists repeated fits.
