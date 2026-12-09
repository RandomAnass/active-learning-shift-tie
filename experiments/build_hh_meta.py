#!/usr/bin/env python
"""Write the per-encoder source metadata (<name>_<encoder>_meta.npz) for HH-RLHF.

The source of every pair is the collection subset (helpful-base, helpful-online, helpful-rejection-sampled,
harmless-base), read from the side-car written by build_hh_subset_sidecar.py.

Usage:
    python build_hh_meta.py
"""
import json, sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import get_full_config
from data_loader import get_cache_path, get_meta_path

C = os.path.join(HERE, "data", "cache")
side = np.load(os.path.join(C, "Anthropic_hh-rlhf_subset_sidecar.npz"), allow_pickle=True)
lab = side["subset_label"].astype(str); spid = np.asarray(side["prompt_ids"])
strat = json.dumps([{"subset": s, "score_gap_bin": 0} for s in lab])
for enc in sys.argv[1:] or ("qwen", "mistral", "llama"):
    cfg = get_full_config(); cfg.data.name = "Anthropic/hh-rlhf"; cfg.embedding.model_type = enc
    cp = get_cache_path(cfg.data, cfg.embedding); mp = get_meta_path(cfg.data, cfg.embedding)
    if not cp.exists():
        print(f"{enc}: cache {cp.name} not present; aborting"); sys.exit(1)
    d = np.load(cp); pid = np.asarray(d["prompt_ids"]); n = len(pid)
    assert not (lab == "unknown").any() and not (lab == "").any(), "side-car has unlabeled rows"
    assert n == len(lab) == len(spid), (n, len(lab), len(spid))
    assert np.array_equal(pid, spid), "prompt ids of the new cache differ from the side-car order"
    np.savez_compressed(mp, prompt_ids=pid, strat_key_json=np.array(strat), n_pairs=np.array(n))
    print(f"{enc}: wrote {mp.name} for {n} pairs; subsets {dict(zip(*np.unique(lab, return_counts=True)))}")
