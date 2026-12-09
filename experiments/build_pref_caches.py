"""Build feature caches and per-pair source metadata for SHP, UltraFeedback, HelpSteer3 and WebGPT.

Outputs per (dataset, encoder):
    data/cache/<name>_<encoder>_<hash>_features.npz   pair features and prompt ids
    data/cache/<name>_<encoder>_meta.npz              prompt ids and source fields

Usage:
    python build_pref_caches.py --dataset shp --embeddings qwen mistral llama
"""
import argparse
import json
import logging
import time

import numpy as np

from config import DataConfig, EmbeddingConfig, DATA_DIR
import data_loader as dl

DATASETS = {
    "shp": "stanfordnlp/SHP",
    "ultrafeedback": "openbmb/UltraFeedback",
    "helpsteer3": "nvidia/HelpSteer3",
    "webgpt": "openai/webgpt_comparisons",
}


def get_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("build")
    log.setLevel(logging.INFO)
    return log


def meta_path(data_config, emb_type):
    name = data_config.name.replace("/", "_").replace(":", "_")
    return DATA_DIR / "cache" / f"{name}_{emb_type}_meta.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--embeddings", nargs="+", default=["qwen"], choices=["qwen", "mistral", "llama"])
    # The physical GPU is selected with CUDA_VISIBLE_DEVICES; --gpu is the index of the visible device.
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--llm_batch_size", type=int, default=8)
    args = ap.parse_args()

    log = get_logger()
    name = DATASETS[args.dataset]
    data_config = DataConfig(name=name, seed=42)

    log.info(f"=== Building {name} ===")
    t0 = time.time()
    pairs, prompt_ids = dl.load_dataset_pairs(data_config, log)
    log.info(f"Loaded {len(pairs)} pairs / {len(np.unique(prompt_ids))} prompts in {time.time()-t0:.1f}s")

    # Metadata, row-aligned with the pairs and hence with Z. Datasets without a per-pair preference
    # strength get strat_key_json and prompt_ids only.
    has_s = "s_strength" in pairs[0]
    s_strength = np.array([p["s_strength"] for p in pairs], dtype=np.float32) if has_s else None
    strat_json = json.dumps([p["strat_key"] for p in pairs])
    for emb_type in args.embeddings:
        mp = meta_path(data_config, emb_type)
        meta_kwargs = dict(prompt_ids=np.asarray(prompt_ids), strat_key_json=np.array(strat_json),
                           n_pairs=np.array(len(pairs)))
        if s_strength is not None:
            meta_kwargs["s_strength"] = s_strength
        np.savez_compressed(mp, **meta_kwargs)
        log.info(f"Saved meta -> {mp}")

    for emb_type in args.embeddings:
        emb_config = EmbeddingConfig(model_type=emb_type, batch_size=args.llm_batch_size, max_length=args.max_length,
                                     use_gpu=True, dtype="float16", gpu_id=args.gpu)
        cache_path = dl.get_cache_path(data_config, emb_config)
        if cache_path.exists():
            log.info(f"SKIP (exists): {cache_path}")
            continue
        log.info(f"Extracting {emb_type} (batch={emb_config.batch_size}, gpu={args.gpu}) -> {cache_path}")
        te = time.time()
        Z = dl.extract_features(pairs, emb_config, log)
        assert Z.shape[0] == len(pairs), (Z.shape, len(pairs))
        dl.save_features(Z, np.ones(len(Z)), np.asarray(prompt_ids), cache_path, log)
        log.info(f"Done {emb_type}: shape={Z.shape} in {time.time()-te:.1f}s")

    log.info(f"=== Finished {name} in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
