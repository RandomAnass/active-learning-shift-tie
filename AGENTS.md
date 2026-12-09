# AGENTS.md

Code and result records for the paper "Active Preference Learning Under Deployment Shift and Ties"
(NeurIPS 2026 FLLMPT workshop).

## Layout

- `experiments/`: experiment scripts (flat; run from inside `experiments/`). `protocol.py` holds the shared
  splits, ridge selection, calibration and record writer; `experiments/README.md` lists the command for
  each record folder and the names of the arms.
- `results/`: JSON and CSV records, one folder per experiment (`allocation/`, `joint/`, `lora/`, `ties/`, `data/`).
- `docs/`: project page (static HTML, served by GitHub Pages).

## Commands

```sh
pip install -r requirements.txt     # Python 3.11
cd experiments && python <script>.py --help
```

Feature extraction and LoRA training need a GPU and the Hugging Face datasets and encoders listed in
`experiments/README.md`; the other scripts run on CPU.

## Conventions

- Allocation records have `config` and `per_seed` (one row per seed, target and tilt, with
  `arms.<arm>.q_acc` / `q_ll`); tie records have `results` (one row per budget and seed, with
  `runs.<criterion>.arms.<arm>.<calibration>.<metric>`) and `summary`.
- Python style: 4 spaces, paths relative to the script's folder.

## Do not

- Do not edit files in `results/`; to change a record, rerun the experiment and replace the file.
- Do not change random seeds or the string `"FLLMPT-v9.1-source-priority"` in
  `experiments/run_allocation.py`; it seeds the source-priority RNG and changing it changes results.
- Do not commit `experiments/data/` or `experiments/results/` (generated; see `.gitignore`).
