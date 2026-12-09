#!/usr/bin/env python3
"""Extract and cache HH-RLHF features for the three encoders (512 tokens, float16, mean pooling).

SHP, UltraFeedback, HelpSteer3 and WebGPT caches are built by build_pref_caches.py.

Usage:
    python extract_features.py --gpu-id 0 --embeddings qwen mistral llama
"""

import argparse
import logging
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_full_config
from data_loader import prepare_data

logger = logging.getLogger('extract')
logger.setLevel(logging.INFO)
h = logging.StreamHandler()
h.setFormatter(logging.Formatter('%(asctime)s | %(message)s',
                                  datefmt='%H:%M:%S'))
logger.addHandler(h)

DATASETS = {
    'hh-rlhf': 'Anthropic/hh-rlhf',
}

EMBEDDINGS = ['qwen', 'mistral', 'llama']


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--gpu-id', type=int, default=0)
    pa.add_argument('--datasets', nargs='+',
                    default=['hh-rlhf'],
                    choices=list(DATASETS.keys()))
    pa.add_argument('--embeddings', nargs='+', default=EMBEDDINGS,
                    choices=EMBEDDINGS)
    pa.add_argument('--max-pairs', type=int, default=None,
                    help='Limit pairs (default: no limit)')
    args = pa.parse_args()

    config = get_full_config()
    config.embedding.gpu_id = args.gpu_id

    total_t0 = time.time()
    results = []

    for ds_key in args.datasets:
        ds_name = DATASETS[ds_key]
        for emb in args.embeddings:
            config.data.name = ds_name
            config.data.max_pairs = args.max_pairs
            config.embedding.model_type = emb

            logger.info(f"\n{'='*60}")
            logger.info(f"  {ds_key} × {emb}")
            logger.info(f"{'='*60}")

            t0 = time.time()
            try:
                Z_pool, y_pool, Z_test, y_test, *_ = prepare_data(
                    config.data, config.embedding, logger
                )
                dt = time.time() - t0
                logger.info(f"  ✓ {ds_key}/{emb}: "
                            f"{Z_pool.shape[0]}×{Z_pool.shape[1]}  "
                            f"({dt:.1f}s)")
                results.append((ds_key, emb, Z_pool.shape, dt, 'OK'))
            except Exception as e:
                dt = time.time() - t0
                logger.error(f"  ✗ {ds_key}/{emb}: {e}  ({dt:.1f}s)")
                results.append((ds_key, emb, None, dt, str(e)))

            # Free GPU memory between LLM models
            if emb in ('qwen', 'mistral', 'llama'):
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                import gc
                gc.collect()

    total = time.time() - total_t0
    logger.info(f"\n{'='*60}")
    logger.info(f"  SUMMARY  ({total/60:.1f} min total)")
    logger.info(f"{'='*60}")
    for ds, emb, shape, dt, status in results:
        if shape:
            logger.info(f"  {ds:>15} × {emb:<8} → {shape[0]:>5}×{shape[1]:<5} "
                        f"({dt:.0f}s)  {status}")
        else:
            logger.info(f"  {ds:>15} × {emb:<8} → FAILED  ({dt:.0f}s)  {status}")


if __name__ == '__main__':
    main()
