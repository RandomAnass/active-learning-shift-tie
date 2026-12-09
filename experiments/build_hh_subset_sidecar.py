"""Write the HH-RLHF subset of every cached pair to data/cache/Anthropic_hh-rlhf_subset_sidecar.npz.

Usage (after extract_features.py):
    python build_hh_subset_sidecar.py
"""
import argparse

import numpy as np

from config import get_full_config
from data_loader import DATA_DIR, get_cache_path

SIDECAR = DATA_DIR / "cache" / "Anthropic_hh-rlhf_subset_sidecar.npz"
SUBSETS = ["helpful-base", "helpful-online", "helpful-rejection-sampled", "harmless-base"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if SIDECAR.exists() and not args.overwrite:
        print(f"SKIP (exists): {SIDECAR}")
        return
    from datasets import load_dataset

    cfg = get_full_config()
    cfg.data.name = "Anthropic/hh-rlhf"
    cfg.embedding.model_type = "qwen"
    prompt_ids = np.load(get_cache_path(cfg.data, cfg.embedding))["prompt_ids"]
    n = len(prompt_ids)
    print(f"HH-RLHF cache has {n} pairs")

    ds_full = load_dataset("Anthropic/hh-rlhf", split="train")
    assert len(ds_full) == n, (len(ds_full), n)
    chosen_to_sub = {}
    for sub in SUBSETS:
        for ex in load_dataset("Anthropic/hh-rlhf", data_dir=sub, split="train"):
            chosen_to_sub[ex["chosen"]] = sub
    labels = np.array([chosen_to_sub.get(ex["chosen"], "unknown") for ex in ds_full], dtype="<U32")
    print(f"unknown: {(labels == 'unknown').sum()}/{n}")
    np.savez_compressed(SIDECAR, prompt_ids=prompt_ids, subset_label=labels)
    print(f"saved {SIDECAR}")


if __name__ == "__main__":
    main()
