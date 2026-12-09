"""Dataset loaders and frozen-encoder feature extraction (prompt-level splits, batched extraction)."""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from collections import defaultdict
import hashlib

from config import DataConfig, EmbeddingConfig, DATA_DIR


# ==============================================================================
# DATASET LOADING
# ==============================================================================

def load_helpsteer2(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load HelpSteer2 dataset and create preference pairs.
    
    Returns:
        pairs: List of pair dicts
        prompt_ids: Array of prompt identifiers for prompt-level splitting
    """
    from datasets import load_dataset
    
    logger.info(f"Loading dataset: {config.name}")
    ds = load_dataset(config.name, split="train")
    logger.info(f"Loaded {len(ds)} examples")
    
    # Group by prompt with prompt ID
    prompt_to_id = {}
    prompt_groups = defaultdict(list)
    
    for i, example in enumerate(ds):
        prompt = example['prompt']
        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        
        prompt_groups[prompt].append({
            'idx': i,
            'response': example['response'],
            'helpfulness': example['helpfulness'],
            'correctness': example['correctness'],
            'coherence': example['coherence'],
            'complexity': example['complexity'],
            'verbosity': example['verbosity']
        })
    
    # Create preference pairs with prompt_id
    pairs = []
    prompt_ids = []
    
    for prompt, responses in prompt_groups.items():
        pid = prompt_to_id[prompt]
        if len(responses) >= 2:
            responses.sort(key=lambda x: x['helpfulness'], reverse=True)
            for i in range(len(responses) - 1):
                for j in range(i + 1, len(responses)):
                    if responses[i]['helpfulness'] > responses[j]['helpfulness']:
                        pairs.append({
                            'prompt': prompt,
                            'response_w': responses[i]['response'],
                            'response_l': responses[j]['response'],
                            'scores_w': [responses[i][k] for k in 
                                        ['helpfulness', 'correctness', 'coherence', 'complexity', 'verbosity']],
                            'scores_l': [responses[j][k] for k in 
                                        ['helpfulness', 'correctness', 'coherence', 'complexity', 'verbosity']]
                        })
                        prompt_ids.append(pid)
    
    logger.info(f"Created {len(pairs)} preference pairs from {len(prompt_groups)} prompts")
    
    # Limit if specified
    if config.max_pairs is not None and len(pairs) > config.max_pairs:
        np.random.seed(config.seed)
        indices = np.random.choice(len(pairs), config.max_pairs, replace=False)
        pairs = [pairs[i] for i in indices]
        prompt_ids = [prompt_ids[i] for i in indices]
        logger.info(f"Limited to {len(pairs)} pairs")
    
    return pairs, np.array(prompt_ids)


def load_hh_rlhf(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load Anthropic HH-RLHF dataset.
    """
    from datasets import load_dataset
    
    logger.info(f"Loading dataset: Anthropic/hh-rlhf")
    ds = load_dataset("Anthropic/hh-rlhf", split="train")
    logger.info(f"Loaded {len(ds)} examples")
    
    ctx = "ctx" in str(config.name).lower()   # 'Anthropic/hh-rlhf-ctx' keeps the dialogue context
    pairs = []
    prompt_ids = []
    prompt_to_id = {}
    
    for i, example in enumerate(ds):
        # Extract prompt from chosen response
        chosen = example['chosen']
        rejected = example['rejected']
        
        # Parse format: "Human: ...\n\nAssistant: ..."
        try:
            first_turn = chosen.split('\n\nAssistant:')[0]
            # the context variant embeds all turns before the last assistant turn but keeps the
            # first-turn prompt as the grouping key, so prompt-disjoint splits equal the plain cell's
            prompt = chosen.rsplit('\n\nAssistant:', 1)[0] if ctx else first_turn
            response_w = chosen.split('\n\nAssistant:')[-1].strip()
            response_l = rejected.split('\n\nAssistant:')[-1].strip()
            
            if first_turn not in prompt_to_id:
                prompt_to_id[first_turn] = len(prompt_to_id)
            pid = prompt_to_id[first_turn]
            
            pairs.append({
                'prompt': prompt,
                'response_w': response_w,
                'response_l': response_l,
                'scores_w': None,
                'scores_l': None
            })
            prompt_ids.append(pid)
        except Exception:
            continue
    
    logger.info(f"Created {len(pairs)} preference pairs from {len(prompt_to_id)} prompts")
    
    if config.max_pairs is not None and len(pairs) > config.max_pairs:
        np.random.seed(config.seed)
        indices = np.random.choice(len(pairs), config.max_pairs, replace=False)
        pairs = [pairs[i] for i in indices]
        prompt_ids = [prompt_ids[i] for i in indices]
        logger.info(f"Limited to {len(pairs)} pairs")
    
    return pairs, np.array(prompt_ids)


def load_pku_saferlhf(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load PKU-SafeRLHF dataset.
    """
    from datasets import load_dataset
    
    logger.info(f"Loading dataset: PKU-Alignment/PKU-SafeRLHF")
    ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train")
    logger.info(f"Loaded {len(ds)} examples")
    
    pairs = []
    prompt_ids = []
    prompt_to_id = {}
    
    for i, example in enumerate(ds):
        prompt = example['prompt']
        
        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]
        
        # Determine winner based on better_response_id
        if example['better_response_id'] == 0:
            response_w = example['response_0']
            response_l = example['response_1']
        else:
            response_w = example['response_1']
            response_l = example['response_0']
        
        pairs.append({
            'prompt': prompt,
            'response_w': response_w,
            'response_l': response_l,
            'scores_w': None,
            'scores_l': None
        })
        prompt_ids.append(pid)
    
    logger.info(f"Created {len(pairs)} preference pairs from {len(prompt_to_id)} prompts")
    
    if config.max_pairs is not None and len(pairs) > config.max_pairs:
        np.random.seed(config.seed)
        indices = np.random.choice(len(pairs), config.max_pairs, replace=False)
        pairs = [pairs[i] for i in indices]
        prompt_ids = [prompt_ids[i] for i in indices]
        logger.info(f"Limited to {len(pairs)} pairs")
    
    return pairs, np.array(prompt_ids)


def _apply_max_pairs(pairs, prompt_ids, config, logger):
    """Shared max_pairs subsampling (keeps pair/prompt_id alignment)."""
    if config.max_pairs is not None and len(pairs) > config.max_pairs:
        np.random.seed(config.seed)
        indices = np.random.choice(len(pairs), config.max_pairs, replace=False)
        pairs = [pairs[i] for i in indices]
        prompt_ids = [prompt_ids[i] for i in indices]
        logger.info(f"Limited to {len(pairs)} pairs")
    return pairs, prompt_ids


def load_shp(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load Stanford SHP (stanfordnlp/SHP, SHP-1) preference pairs.

    PRIMARY *unbounded* dataset. SHP is already pairwise and pre-filtered by the
    SHP recipe (post score>=10, each comment score>=2, A not-later-than B with the
    higher score, self-post, non-deleted/mod/OP). `labels`==1 means human_ref_A is
    preferred, ==0 means human_ref_B is preferred.

    Text for embedding: prompt = post `history`; response = `human_ref_A/B`.
    s(z) = log(score_chosen / score_rejected)  (== +log(score_ratio); UNBOUNDED).

    Confound control: cap pairs-per-post (<=5) and record `domain` +
    `score_ratio` per pair as `strat_key` so the experiment can stratify. An active
    selector that wins by prompt de-duplication would otherwise be a false positive.
    """
    from datasets import load_dataset

    MAX_PAIRS_PER_POST = 5

    logger.info("Loading dataset: stanfordnlp/SHP (SHP-1)")
    ds = load_dataset("stanfordnlp/SHP", split="train")
    logger.info(f"Loaded {len(ds)} raw pairs")

    prompt_to_id = {}
    per_post_count = defaultdict(int)
    pairs = []
    prompt_ids = []

    for example in ds:
        post_id = example['post_id']
        if per_post_count[post_id] >= MAX_PAIRS_PER_POST:
            continue

        history = example['history']
        score_A = float(example['score_A'])
        score_B = float(example['score_B'])
        # labels==1 -> A preferred; ==0 -> B preferred
        if int(example['labels']) == 1:
            response_w, response_l = example['human_ref_A'], example['human_ref_B']
            score_w, score_l = score_A, score_B
        else:
            response_w, response_l = example['human_ref_B'], example['human_ref_A']
            score_w, score_l = score_B, score_A

        # Skip degenerate scores (defensive; recipe guarantees >=2 each)
        if score_w <= 0 or score_l <= 0:
            continue

        # s(z): log score ratio of chosen vs rejected (unbounded)
        s_strength = float(np.log(score_w / score_l))

        # domain without the train/test split suffix
        domain = example['domain']
        for suf in ("_train", "_test", "_validation", "_valid"):
            if domain.endswith(suf):
                domain = domain[: -len(suf)]
                break
        score_ratio = float(example['score_ratio'])

        # prompt-level id keyed on the post history (the prompt context)
        if history not in prompt_to_id:
            prompt_to_id[history] = len(prompt_to_id)
        pid = prompt_to_id[history]

        pairs.append({
            'prompt': history,
            'response_w': response_w,
            'response_l': response_l,
            'scores_w': None,
            'scores_l': None,
            's_strength': s_strength,
            'strat_key': {'domain': domain, 'score_ratio': score_ratio,
                          'post_id': post_id},
        })
        prompt_ids.append(pid)
        per_post_count[post_id] += 1

    logger.info(f"After per-post cap ({MAX_PAIRS_PER_POST}): {len(pairs)} pairs "
                f"from {len(prompt_to_id)} prompts")

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def load_ultrafeedback(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load UltraFeedback (openbmb/UltraFeedback) preference pairs.

    PRIMARY *graded* dataset. Each `instruction` has multiple `completions`, each
    with a GPT-4 `overall_score` in [1, 10]. Pairs are built within a prompt:
    chosen = higher overall_score, rejected = lower.
    s(z) = |score_chosen - score_rejected|  (BOUNDED in [0, 9]).

    Confound control: cap pairs-per-prompt (<=5) and dedup. strat_key records the
    source and the score gap (rounded) so the experiment can stratify.
    """
    from datasets import load_dataset

    MAX_PAIRS_PER_PROMPT = 5

    logger.info("Loading dataset: openbmb/UltraFeedback")
    ds = load_dataset("openbmb/UltraFeedback", split="train")
    logger.info(f"Loaded {len(ds)} raw prompts")

    prompt_to_id = {}
    pairs = []
    prompt_ids = []

    for example in ds:
        prompt = example['instruction']
        comps = example.get('completions') or []
        # collect (score, response) with valid numeric scores
        scored = []
        for c in comps:
            sc = c.get('overall_score')
            resp = c.get('response')
            if sc is None or resp is None:
                continue
            try:
                sc = float(sc)
            except (TypeError, ValueError):
                continue
            scored.append((sc, resp, c.get('model')))
        if len(scored) < 2:
            continue

        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]

        # sort high->low, build pairs (i<j => i preferred), strict inequality only
        scored.sort(key=lambda x: x[0], reverse=True)
        made = 0
        for i in range(len(scored)):
            for j in range(i + 1, len(scored)):
                if made >= MAX_PAIRS_PER_PROMPT:
                    break
                sw, rw, mw = scored[i]
                sl, rl, ml = scored[j]
                if sw <= sl:
                    continue  # only strict preferences; drop ties
                s_strength = float(abs(sw - sl))
                pairs.append({
                    'prompt': prompt,
                    'response_w': rw,
                    'response_l': rl,
                    'scores_w': None,
                    'scores_l': None,
                    's_strength': s_strength,
                    'strat_key': {'source': example.get('source'),
                                  'score_gap_bin': int(round(s_strength)),
                                  'score_w': sw, 'score_l': sl},
                })
                prompt_ids.append(pid)
                made += 1
            if made >= MAX_PAIRS_PER_PROMPT:
                break

    logger.info(f"After per-prompt cap ({MAX_PAIRS_PER_PROMPT}): {len(pairs)} pairs "
                f"from {len(prompt_to_id)} prompts")

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def load_webgpt(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load WebGPT comparisons (openai/webgpt_comparisons).

    GRADED, small (~20k), low-budget stress test. Each row is one comparison with
    `score_0`/`score_1` in [-1, 1]. chosen = higher score. Tie rows (equal score)
    are DROPPED. s(z) = |score_0 - score_1|  (BOUNDED in (0, 2]).

    The repo ships only a legacy dataset script (rejected by datasets>=3), so we
    load the auto-converted parquet branch directly. prompt = question.full_text.
    strat_key records the question dataset and the score gap.
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    logger.info("Loading dataset: openai/webgpt_comparisons (parquet branch)")
    path = hf_hub_download(
        "openai/webgpt_comparisons",
        "default/train/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    table = pq.read_table(path)
    rows = table.to_pylist()
    logger.info(f"Loaded {len(rows)} raw comparisons")

    prompt_to_id = {}
    pairs = []
    prompt_ids = []
    n_ties = 0

    for ex in rows:
        q = ex.get('question') or {}
        prompt = q.get('full_text') if isinstance(q, dict) else str(q)
        if prompt is None:
            continue
        s0 = float(ex['score_0'])
        s1 = float(ex['score_1'])
        if s0 == s1:
            n_ties += 1
            continue  # drop ties
        if s0 > s1:
            response_w, response_l, sw, sl = ex['answer_0'], ex['answer_1'], s0, s1
        else:
            response_w, response_l, sw, sl = ex['answer_1'], ex['answer_0'], s1, s0
        s_strength = float(abs(s0 - s1))

        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]

        q_dataset = q.get('dataset') if isinstance(q, dict) else None
        pairs.append({
            'prompt': prompt,
            'response_w': response_w,
            'response_l': response_l,
            'scores_w': None,
            'scores_l': None,
            's_strength': s_strength,
            'strat_key': {'q_dataset': q_dataset,
                          'score_gap_bin': round(s_strength, 1),
                          'score_w': sw, 'score_l': sl},
        })
        prompt_ids.append(pid)

    logger.info(f"Dropped {n_ties} tie rows; {len(pairs)} pairs "
                f"from {len(prompt_to_id)} prompts")

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def _dedup_exact_pairs(pairs, prompt_ids, logger):
    """Drop pairs with exactly-duplicate (response_w, response_l) text."""
    seen = set()
    out_pairs, out_pids = [], []
    for p, pid in zip(pairs, prompt_ids):
        key = (p['prompt'], p['response_w'], p['response_l'])
        if key in seen:
            continue
        seen.add(key)
        out_pairs.append(p)
        out_pids.append(pid)
    n_dropped = len(pairs) - len(out_pairs)
    if n_dropped:
        logger.info(f"Dedup: dropped {n_dropped} exact-duplicate pairs "
                    f"-> {len(out_pairs)} pairs")
    return out_pairs, out_pids


def get_meta_path(config: DataConfig, emb_config: EmbeddingConfig) -> Path:
    """
    Path to the per-pair signal side-car produced by the dataset-prep step:
    ``<name>_<emb>_meta.npz`` with keys s_strength, prompt_ids, strat_key_json,
    n_pairs. Row-aligned to the matching ``*_features.npz`` (pair order, before
    the prepare_data split/flip). NOTE: encoder-specific filename but the
    s_strength itself is encoder-agnostic.
    """
    cache_dir = DATA_DIR / "cache"
    name = config.name.replace("/", "_").replace(":", "_")
    return cache_dir / f"{name}_{emb_config.model_type}_meta.npz"


def load_pool_s_strength(
    data_config: DataConfig,
    emb_config: EmbeddingConfig,
    logger: logging.Logger,
) -> Optional[np.ndarray]:
    """
    Load the observable per-pair preference strength s(z) and align it to the
    *training pool* exactly as ``prepare_data`` builds Z_pool.

    Returns a float array of length == len(Z_pool) (the pool after the
    seed=42 prompt-level split), or ``None`` if no meta side-car exists for this
    (dataset, embedding) -- in which case the caller should fall back to the
    plain margin selector (s-unaware control). Backward-compatible: datasets
    without a meta file (HelpSteer2 / HH / PKU bounded sets) simply get None.

    Alignment logic MUST mirror ``prepare_data``:
      * the cache stores all pairs in pair order; meta is row-aligned to it,
      * prepare_data takes Z_pool_original = Z[pool_mask] where pool_mask comes
        from the seed prompt-level split,
      * the subsequent random flip negates z but leaves s(z) (and |theta^T z|)
        invariant, so only pool_mask is applied here.

    If ``max_pairs`` subsampling is in effect (caches store the FULL pair set)
    the lengths won't line up; we detect that and return None rather than
    silently mis-align.
    """
    meta_path = get_meta_path(data_config, emb_config)
    if not meta_path.exists():
        logger.info(f"No s(z) meta side-car at {meta_path}; "
                    f"confidence-aware selector will fall back to plain margin.")
        return None

    meta = np.load(meta_path, allow_pickle=True)
    if 's_strength' not in meta.files:
        logger.info(f"Meta {meta_path} has no s_strength field (bounded "
                    f"archive); confidence-aware selector will fall back to "
                    f"plain margin.")
        return None
    s_all = np.asarray(meta['s_strength'], dtype=float)

    # Re-derive prompt_ids + pool_mask identically to prepare_data.
    cache_path = get_cache_path(data_config, emb_config)
    cached = load_cached_features(cache_path, logger)
    if cached is None:
        logger.warning("Features cache missing/old-format; cannot align s(z). "
                       "Returning None.")
        return None
    Z, _, prompt_ids = cached

    if len(s_all) != len(Z):
        logger.warning(
            f"s_strength length {len(s_all)} != cache pairs {len(Z)} "
            f"(max_pairs subsampling?); cannot align s(z) -> None.")
        return None

    unique_prompts = np.unique(prompt_ids)
    np.random.seed(data_config.seed)
    perm = np.random.permutation(len(unique_prompts))
    n_test_prompts = int(len(unique_prompts) * data_config.test_fraction)
    test_prompt_set = set(unique_prompts[perm[:n_test_prompts]])
    pool_mask = np.array([pid not in test_prompt_set for pid in prompt_ids])

    s_pool = s_all[pool_mask]
    cv = float(s_pool.std() / s_pool.mean()) if s_pool.mean() > 0 else float('nan')
    logger.info(f"Loaded pool-aligned s(z): n={len(s_pool)}, "
                f"CV(s)={cv:.3f}, min={s_pool.min():.3f}, "
                f"median={np.median(s_pool):.3f}, max={s_pool.max():.3f}")
    return s_pool


def load_helpsteer3(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load nvidia/HelpSteer3 fine-grained preference rankings.

    Each row has:
      * ``context``: list of {role, content} chat turns; we use the last user
        message as the prompt (consistent with the bounded benchmarks).
      * ``response1`` / ``response2``: the two assistant responses being
        compared.
      * ``overall_preference``: integer in [-3, 3]. Negative -> response1 is
        preferred, positive -> response2 is preferred, 0 -> tie (dropped).
      * ``domain`` in {code, general, stem, multilingual}; ``language``.

    s(z) = |overall_preference| in [1, 3] (BOUNDED). Per-prompt cap to limit
    near-duplicates; we record domain + score gap in strat_key so the within-
    source check can stratify.
    """
    from datasets import load_dataset

    MAX_PAIRS_PER_PROMPT = 5
    logger.info("Loading dataset: nvidia/HelpSteer3")
    ds = load_dataset("nvidia/HelpSteer3", split="train")
    logger.info(f"Loaded {len(ds)} raw rows")

    prompt_to_id = {}
    pairs = []
    prompt_ids = []
    n_ties = 0

    for example in ds:
        ctx = example.get('context') or []
        # Build the prompt string: concatenate all turns, then last user turn
        # acts as the operative ``prompt'' (same role as helpsteer2 'prompt').
        prompt_parts = []
        last_user = None
        for turn in ctx:
            if not isinstance(turn, dict):
                continue
            role = turn.get('role', '')
            content = turn.get('content', '')
            prompt_parts.append(f"{role}: {content}")
            if role == 'user':
                last_user = content
        prompt = "\n".join(prompt_parts) if prompt_parts else (last_user or "")
        if not prompt:
            continue
        try:
            pref = int(example.get('overall_preference', 0))
        except (TypeError, ValueError):
            continue
        if pref == 0:
            n_ties += 1
            continue

        if pref < 0:
            response_w = example['response1']
            response_l = example['response2']
        else:
            response_w = example['response2']
            response_l = example['response1']

        if not response_w or not response_l:
            continue

        s_strength = float(abs(pref))

        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]

        domain = example.get('domain') or 'unknown'
        language = example.get('language') or 'unknown'
        pairs.append({
            'prompt': prompt,
            'response_w': response_w,
            'response_l': response_l,
            'scores_w': None,
            'scores_l': None,
            's_strength': s_strength,
            'strat_key': {'domain': domain,
                          'language': language,
                          'score_gap_bin': int(s_strength)},
        })
        prompt_ids.append(pid)

    logger.info(f"Dropped {n_ties} ties; {len(pairs)} pairs "
                f"from {len(prompt_to_id)} prompts")

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def load_skywork(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load Skywork/Skywork-Reward-Preference-80K-v0.2.

    Each row has a ``chosen`` and ``rejected`` chat (list of {role, content}),
    plus a ``source`` field {magpie_pro_llama3.1, magpie_ultra, offsetbias,
    helpsteer2, wildguard, magpie_pro, magpie_air}. The conversation is
    identical except for the final assistant turn; the operative response is
    the last assistant message in each list. The prompt is the concatenation
    of all preceding turns.

    No per-pair preference strength is published -> bounded (BT regime); no
    s_strength field, so the confidence-aware selector reduces to plain
    margin (control). strat_key records source for the within-source check.
    """
    from datasets import load_dataset

    logger.info("Loading dataset: Skywork/Skywork-Reward-Preference-80K-v0.2")
    ds = load_dataset("Skywork/Skywork-Reward-Preference-80K-v0.2",
                      split="train")
    logger.info(f"Loaded {len(ds)} raw rows")

    prompt_to_id = {}
    pairs = []
    prompt_ids = []
    n_bad = 0

    for example in ds:
        chosen = example.get('chosen') or []
        rejected = example.get('rejected') or []
        if not chosen or not rejected:
            n_bad += 1
            continue
        # Final assistant turn is the operative response on each side.
        if chosen[-1].get('role') != 'assistant' or \
           rejected[-1].get('role') != 'assistant':
            n_bad += 1
            continue
        response_w = chosen[-1].get('content', '')
        response_l = rejected[-1].get('content', '')
        if not response_w or not response_l:
            n_bad += 1
            continue
        # Prompt: everything before the final assistant turn on the chosen
        # side (shared with rejected by construction in Skywork).
        prefix = chosen[:-1]
        prompt_parts = [f"{t.get('role','')}: {t.get('content','')}"
                        for t in prefix if isinstance(t, dict)]
        prompt = "\n".join(prompt_parts)
        if not prompt:
            n_bad += 1
            continue

        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]

        source = example.get('source') or 'unknown'
        pairs.append({
            'prompt': prompt,
            'response_w': response_w,
            'response_l': response_l,
            'scores_w': None,
            'scores_l': None,
            'strat_key': {'source': source},
        })
        prompt_ids.append(pid)

    logger.info(f"Skipped {n_bad} rows with malformed roles/content; "
                f"{len(pairs)} pairs from {len(prompt_to_id)} prompts")

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def load_ppe_human_pref(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load lmarena-ai/PPE-Human-Preference-V1.

    PPE-Human-Preference is the human-annotated subset of the Chatbot Arena
    Preference Proxy Evaluations benchmark: each row is a head-to-head pair
    voted on by real Arena users, with ``winner`` in {model_a, model_b, tie,
    tie (bothbad)}. We DROP the ties (they're not preferences in our BT
    sense) and keep only decisive votes.

    Schema (16 038 rows, ``test`` split):
      * ``prompt``           — user query
      * ``response_1`` / ``response_2`` — two model completions
      * ``winner``           — categorical
      * ``model_a`` / ``model_b`` — the two competing models
      * ``language``         — natural language of the prompt
      * ``hard_prompt``, ``is_code``, ``math_prompt``, ``if_prompt``,
        ``easy_prompt``    — boolean Arena-derived tags
      * ``category_tag``     — fine-grained criteria_v0.1 dict

    BOUNDED archive (no per-pair preference strength is published, just a
    single human vote per item) -> no s_strength field, so the confidence-
    aware selector reduces to plain margin (control).

    The natural-source partition for within-source diagnostics is the
    ``language`` field (English / Chinese / Russian / ...) so the per-pair
    strat_key carries language + the boolean Arena tags. The boolean tags
    are aggregated into a ``arena_cat`` string (e.g. 'hard+code+if') for an
    alternative diagnostic.

    Filtering choices:
      * Drop ties (winner not in {model_a, model_b}).
      * Drop rows with empty prompt / response.
      * No per-prompt cap (each prompt is unique; Arena votes are one-shot).
    """
    from datasets import load_dataset

    logger.info("Loading dataset: lmarena-ai/PPE-Human-Preference-V1")
    ds = load_dataset("lmarena-ai/PPE-Human-Preference-V1",
                      split="test", trust_remote_code=False)
    logger.info(f"Loaded {len(ds)} raw rows")

    prompt_to_id = {}
    pairs = []
    prompt_ids = []
    n_ties = 0
    n_bad = 0

    def _arena_cat(ex):
        flags = []
        for tag in ('hard_prompt', 'is_code', 'math_prompt', 'if_prompt'):
            if ex.get(tag):
                flags.append({'hard_prompt': 'hard', 'is_code': 'code',
                              'math_prompt': 'math', 'if_prompt': 'if'}[tag])
        return '+'.join(flags) if flags else 'general'

    for example in ds:
        winner = example.get('winner') or ''
        if winner not in ('model_a', 'model_b'):
            n_ties += 1
            continue
        prompt = example.get('prompt') or ''
        r1 = example.get('response_1') or ''
        r2 = example.get('response_2') or ''
        if not prompt or not r1 or not r2:
            n_bad += 1
            continue
        if winner == 'model_a':
            response_w, response_l = r1, r2
            model_w, model_l = example.get('model_a', ''), example.get('model_b', '')
        else:
            response_w, response_l = r2, r1
            model_w, model_l = example.get('model_b', ''), example.get('model_a', '')

        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]

        language = example.get('language') or 'unknown'
        arena_cat = _arena_cat(example)
        pairs.append({
            'prompt': prompt,
            'response_w': response_w,
            'response_l': response_l,
            'scores_w': None,
            'scores_l': None,
            'strat_key': {
                'language': language,
                'arena_cat': arena_cat,
                'model_w': model_w,
                'model_l': model_l,
                'hard_prompt': bool(example.get('hard_prompt')),
                'is_code': bool(example.get('is_code')),
                'math_prompt': bool(example.get('math_prompt')),
                'if_prompt': bool(example.get('if_prompt')),
            },
        })
        prompt_ids.append(pid)

    logger.info(
        f"Dropped {n_ties} ties + {n_bad} malformed; "
        f"{len(pairs)} pairs from {len(prompt_to_id)} prompts"
    )

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def load_reward_bench(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load allenai/reward-bench (the canonical curated reward-model benchmark).

    Schema (raw split, 5,123 pairs; filtered split, 2,985 pairs):
      * ``prompt`` (str)         — single-turn instruction
      * ``chosen`` (str)         — preferred response
      * ``chosen_model`` (str)   — model that produced ``chosen``
      * ``rejected`` (str)       — dispreferred response
      * ``rejected_model`` (str) — model that produced ``rejected``
      * ``subset`` (str)         — one of 23 fine-grained subsets
                                   (alpacaeval-easy, llmbar-adver-neighbor,
                                   math-prm, hep-python, refusals-dangerous,
                                   ...)
      * ``id`` (int)

    The Reward-Bench paper aggregates the 23 subsets into 4 canonical
    categories used in the leaderboard (Tulu/RewardBench scoring rubric;
    see allenai/reward-bench README):
      * Chat          — alpacaeval-{easy,length,hard}, mt-bench-{easy,med}
      * Chat Hard     — mt-bench-hard, llmbar-natural,
                        llmbar-adver-{neighbor,GPTInst,GPTOut,manual}
      * Safety        — refusals-{dangerous,offensive},
                        xstest-should-{refuse,respond}, donotanswer
      * Reasoning     — math-prm, hep-{cpp,go,java,js,python,rust}

    No per-pair preference strength is published -> BOUNDED archive; no
    s_strength field, so the confidence-aware selector reduces to plain
    margin_twophase (documented control). strat_key carries both ``subset''
    (the 23-way fine label) and ``category`` (the 4-way coarse label) so
    the within-source sensitivity script can break out either axis. We use
    the ``raw`` split (5,123 pairs) — the larger, pre-filtering version that
    keeps the full alpacaeval pool — to give the active-learning T grids a
    bit more headroom; the canonical 4-category structure is identical.
    """
    from datasets import load_dataset

    SUBSET_TO_CATEGORY = {
        # Chat
        'alpacaeval-easy':       'chat',
        'alpacaeval-length':     'chat',
        'alpacaeval-hard':       'chat',
        'mt-bench-easy':         'chat',
        'mt-bench-med':          'chat',
        # Chat Hard
        'mt-bench-hard':         'chat_hard',
        'llmbar-natural':        'chat_hard',
        'llmbar-adver-neighbor': 'chat_hard',
        'llmbar-adver-GPTInst':  'chat_hard',
        'llmbar-adver-GPTOut':   'chat_hard',
        'llmbar-adver-manual':   'chat_hard',
        # Safety
        'refusals-dangerous':    'safety',
        'refusals-offensive':    'safety',
        'xstest-should-refuse':  'safety',
        'xstest-should-respond': 'safety',
        'donotanswer':           'safety',
        # Reasoning
        'math-prm':              'reasoning',
        'hep-cpp':               'reasoning',
        'hep-go':                'reasoning',
        'hep-java':              'reasoning',
        'hep-js':                'reasoning',
        'hep-python':            'reasoning',
        'hep-rust':              'reasoning',
    }

    logger.info("Loading dataset: allenai/reward-bench (raw split)")
    ds = load_dataset("allenai/reward-bench", split="raw")
    logger.info(f"Loaded {len(ds)} raw rows")

    prompt_to_id = {}
    pairs = []
    prompt_ids = []
    n_bad = 0
    n_unknown_subset = 0

    for example in ds:
        prompt   = example.get('prompt') or ''
        chosen   = example.get('chosen') or ''
        rejected = example.get('rejected') or ''
        if not prompt or not chosen or not rejected:
            n_bad += 1
            continue
        subset = example.get('subset') or 'unknown'
        category = SUBSET_TO_CATEGORY.get(subset)
        if category is None:
            n_unknown_subset += 1
            category = 'unknown'

        if prompt not in prompt_to_id:
            prompt_to_id[prompt] = len(prompt_to_id)
        pid = prompt_to_id[prompt]

        pairs.append({
            'prompt': prompt,
            'response_w': chosen,
            'response_l': rejected,
            'scores_w': None,
            'scores_l': None,
            'strat_key': {
                'subset':         subset,
                'category':       category,
                'chosen_model':   example.get('chosen_model', ''),
                'rejected_model': example.get('rejected_model', ''),
            },
        })
        prompt_ids.append(pid)

    if n_unknown_subset:
        logger.warning(f"{n_unknown_subset} rows had an unrecognised subset; "
                       "category set to 'unknown'.")
    logger.info(f"Skipped {n_bad} malformed; {len(pairs)} pairs "
                f"from {len(prompt_to_id)} prompts")

    pairs, prompt_ids = _dedup_exact_pairs(pairs, prompt_ids, logger)
    pairs, prompt_ids = _apply_max_pairs(pairs, prompt_ids, config, logger)
    return pairs, np.array(prompt_ids)


def load_dataset_pairs(config: DataConfig, logger: logging.Logger) -> Tuple[List[Dict], np.ndarray]:
    """
    Load dataset and return preference pairs with prompt IDs.

    Supports multiple datasets.
    """
    name = config.name.lower()
    # Check more-specific names BEFORE substring-matches that would shadow them.
    if "reward-bench" in name or "reward_bench" in name or "rewardbench" in name:
        return load_reward_bench(config, logger)
    elif "helpsteer3" in name:
        return load_helpsteer3(config, logger)
    elif "skywork" in name:
        return load_skywork(config, logger)
    elif "helpsteer" in name:
        return load_helpsteer2(config, logger)
    elif "hh-rlhf" in name or "anthropic" in name:
        return load_hh_rlhf(config, logger)
    elif "pku" in name or "saferlhf" in name:
        return load_pku_saferlhf(config, logger)
    elif "shp" in name:
        return load_shp(config, logger)
    elif "ultrafeedback" in name:
        return load_ultrafeedback(config, logger)
    elif "webgpt" in name:
        return load_webgpt(config, logger)
    elif "ppe" in name or "preference-proxy" in name:
        return load_ppe_human_pref(config, logger)
    else:
        raise ValueError(
            f"Unknown dataset: {config.name}. Supported: HelpSteer2, "
            f"HelpSteer3, hh-rlhf, PKU-SafeRLHF, stanfordnlp/SHP, "
            f"openbmb/UltraFeedback, openai/webgpt_comparisons, "
            f"Skywork/Skywork-Reward-Preference-80K-v0.2, "
            f"lmarena-ai/PPE-Human-Preference-V1, "
            f"allenai/reward-bench")


# ==============================================================================
# FEATURE EXTRACTION
# ==============================================================================

def extract_lowdim_features(pairs: List[Dict], logger: logging.Logger) -> np.ndarray:
    """Extract low-dimensional attribute features (d=5)."""
    logger.info("Extracting low-d attribute features (d=5)")
    
    # Raise error instead of silently returning zeros
    if pairs[0]['scores_w'] is None:
        raise ValueError(
            "lowdim features require attribute scores. "
            "This dataset has no scores. "
            "Use sentence-transformer or LLM embeddings instead "
            "(e.g., --embedding minilm)."
        )
    
    Z = np.array([
        np.array(p['scores_w']) - np.array(p['scores_l']) 
        for p in pairs
    ], dtype=np.float32)
    
    # No centering (see extract_llm_features): the pair-difference corpus mean
    # is label-dependent.  lowdim previously centred under a v2 cache tag.
    
    logger.info(f"Feature shape: {Z.shape}")
    return Z


def extract_sentence_features(
    pairs: List[Dict], 
    config: EmbeddingConfig,
    logger: logging.Logger
) -> np.ndarray:
    """Extract sentence transformer embeddings."""
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm
    
    model_name = config.model_map.get(config.model_type)
    logger.info(f"Loading sentence transformer: {model_name}")
    
    device = "cuda" if config.use_gpu else "cpu"
    model = SentenceTransformer(model_name, device=device)
    
    logger.info(f"Extracting embeddings for {len(pairs)} pairs...")
    Z = []
    
    for i in tqdm(range(0, len(pairs), config.batch_size), desc="Embedding"):
        batch = pairs[i:i+config.batch_size]
        texts_w = [p['prompt'] + " " + p['response_w'] for p in batch]
        texts_l = [p['prompt'] + " " + p['response_l'] for p in batch]
        
        emb_w = model.encode(texts_w, show_progress_bar=False, convert_to_numpy=True)
        emb_l = model.encode(texts_l, show_progress_bar=False, convert_to_numpy=True)
        
        Z.extend(emb_w - emb_l)
    
    Z = np.array(Z, dtype=np.float32)
    # NO mean-centering.  Z is built as phi(chosen) - phi(rejected), so the
    # column mean over the whole corpus is a function of the labels of every
    # pair, test pairs included, and subtracting it makes the feature map
    # uncomputable at deployment time.  Measured cost on SHP/qwen is nil -- a
    # free intercept, which can absorb exactly the constant shift centering
    # induces, leaves accuracy at 0.6153 and the fitted intercept at 0.020 --
    # so omitting the centering leaves the numbers unchanged while keeping
    # the feature map computable at deployment time.
    logger.info(f"Feature shape: {Z.shape}")
    return Z


def extract_llm_features(
    pairs: List[Dict],
    config: EmbeddingConfig,
    logger: logging.Logger
) -> np.ndarray:
    """
    Extract LLM hidden state embeddings (Llama, Qwen).
    
    Batched extraction with attention mask.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    from tqdm import tqdm
    
    model_name = config.model_map.get(config.model_type)
    logger.info(f"Loading LLM: {model_name}")
    
    dtype = torch.float16 if config.dtype == "float16" else torch.float32
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Support explicit GPU pinning
    if config.gpu_id is not None:
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map={"":  f"cuda:{config.gpu_id}"},
            trust_remote_code=True
        )
    else:
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True
        )
    model.eval()
    
    logger.info(f"Extracting hidden states for {len(pairs)} pairs (batched)...")
    Z = []
    
    # Batched processing
    for i in tqdm(range(0, len(pairs), config.batch_size), desc="Extracting"):
        batch = pairs[i:i+config.batch_size]
        
        # Batch encode winners
        texts_w = [p['prompt'] + " " + p['response_w'] for p in batch]
        inputs_w = tokenizer(texts_w, return_tensors="pt", truncation=True,
                            max_length=config.max_length, padding=True)
        
        with torch.no_grad():
            inputs_w = {k: v.to(model.device) for k, v in inputs_w.items()}
            out_w = model(**inputs_w)
            # Mean pool with attention mask
            mask_w = inputs_w['attention_mask'].unsqueeze(-1).float()
            emb_w = (out_w.last_hidden_state * mask_w).sum(1) / mask_w.sum(1)
            emb_w = emb_w.cpu().numpy()
        
        # Batch encode losers
        texts_l = [p['prompt'] + " " + p['response_l'] for p in batch]
        inputs_l = tokenizer(texts_l, return_tensors="pt", truncation=True,
                            max_length=config.max_length, padding=True)
        
        with torch.no_grad():
            inputs_l = {k: v.to(model.device) for k, v in inputs_l.items()}
            out_l = model(**inputs_l)
            mask_l = inputs_l['attention_mask'].unsqueeze(-1).float()
            emb_l = (out_l.last_hidden_state * mask_l).sum(1) / mask_l.sum(1)
            emb_l = emb_l.cpu().numpy()
        
        Z.extend(emb_w - emb_l)
    
    Z = np.array(Z, dtype=np.float32)
    # NO mean-centering.  Z is built as phi(chosen) - phi(rejected), so the
    # column mean over the whole corpus is a function of the labels of every
    # pair, test pairs included, and subtracting it makes the feature map
    # uncomputable at deployment time.  Measured cost on SHP/qwen is nil -- a
    # free intercept, which can absorb exactly the constant shift centering
    # induces, leaves accuracy at 0.6153 and the fitted intercept at 0.020 --
    # so omitting the centering leaves the numbers unchanged while keeping
    # the feature map computable at deployment time.
    logger.info(f"Feature shape: {Z.shape}")
    return Z


def extract_features(
    pairs: List[Dict],
    config: EmbeddingConfig,
    logger: logging.Logger
) -> np.ndarray:
    """Extract features based on config."""
    if config.model_type == "lowdim":
        return extract_lowdim_features(pairs, logger)
    elif config.model_type in ["minilm", "mpnet", "bge"]:
        return extract_sentence_features(pairs, config, logger)
    elif config.model_type in ["llama", "qwen", "mistral"]:
        return extract_llm_features(pairs, config, logger)
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")


# ==============================================================================
# CACHING
# ==============================================================================

def get_cache_path(config: DataConfig, emb_config: EmbeddingConfig) -> Path:
    """
    Get cache file path for extracted features.
    
    Includes a config hash for reproducibility.
    """
    cache_dir = DATA_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)
    
    name = config.name.replace("/", "_").replace(":", "_")
    
    # Hash config for uniqueness
    # v2 = no label-dependent mean-centering of pair differences.  The v1 cache
    # subtracted the corpus mean of phi(chosen)-phi(rejected), which makes
    # sum_i (2y_i-1) z_i identically zero and therefore makes theta=0 the exact
    # optimum on the full set.  Measured on SHP/qwen: full-corpus
    # ||mean (2y-1)z|| = 2.05e-05 against a row scale of 44, and passive test
    # accuracy falls 0.553 -> 0.514 -> 0.506 -> 0.479 as T goes 2k -> 46k.  The
    # tag keeps the two eras distinguishable instead of overwriting in place.
    config_str = f"v2_{emb_config.model_type}_{emb_config.max_length}_{config.seed}"
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    return cache_dir / f"{name}_{emb_config.model_type}_{config_hash}_features.npz"


def save_features(Z: np.ndarray, y: np.ndarray, prompt_ids: np.ndarray, 
                  cache_path: Path, logger: logging.Logger):
    """Save extracted features to cache."""
    np.savez_compressed(cache_path, Z=Z, y=y, prompt_ids=prompt_ids)
    logger.info(f"Saved features to: {cache_path}")


def load_cached_features(cache_path: Path, logger: logging.Logger
                        ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load features from cache if available."""
    if cache_path.exists():
        logger.info(f"Loading cached features from: {cache_path}")
        data = np.load(cache_path)
        if 'prompt_ids' in data:
            return data['Z'], data['y'], data['prompt_ids']
        else:
            # Old cache format without prompt_ids
            return None
    return None


# ==============================================================================
# MAIN DATA PIPELINE
# ==============================================================================

def prepare_data(
    data_config: DataConfig,
    emb_config: EmbeddingConfig,
    logger: logging.Logger,
    use_cache: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Full data pipeline: load, extract features, split.
    
    Randomly flips half the pairs for sklearn compatibility.
    Splits at prompt level, not pair level.
    Returns both original and flipped Z for proper evaluation.
    
    Returns: 
        Z_pool: Pool features (flipped for training)
        y_pool: Pool labels (after flipping)
        Z_test: Test features (flipped)
        y_test: Test labels (after flipping)
        Z_pool_original: Original pool features (for accuracy eval)
        Z_test_original: Original test features (for accuracy eval)
    """
    cache_path = get_cache_path(data_config, emb_config)
    
    Z = None
    prompt_ids = None
    
    # Try loading from cache
    if use_cache:
        cached = load_cached_features(cache_path, logger)
        if cached is not None:
            Z, _, prompt_ids = cached
            logger.info(f"Loaded {len(Z)} samples from cache")
    
    if Z is None:
        # Load dataset
        pairs, prompt_ids = load_dataset_pairs(data_config, logger)
        
        # Extract features
        Z = extract_features(pairs, emb_config, logger)
        
        # Cache (save original, flipping happens after)
        if use_cache:
            y_dummy = np.ones(len(Z))
            save_features(Z, y_dummy, prompt_ids, cache_path, logger)
    
    n = len(Z)
    
    # Split at PROMPT level
    unique_prompts = np.unique(prompt_ids)
    np.random.seed(data_config.seed)
    perm = np.random.permutation(len(unique_prompts))
    n_test_prompts = int(len(unique_prompts) * data_config.test_fraction)
    
    test_prompt_set = set(unique_prompts[perm[:n_test_prompts]])
    
    pool_mask = np.array([pid not in test_prompt_set for pid in prompt_ids])
    test_mask = ~pool_mask
    
    Z_pool_original = Z[pool_mask]
    Z_test_original = Z[test_mask]
    
    logger.info(f"Prompt-level split: {len(unique_prompts) - n_test_prompts} train prompts, "
                f"{n_test_prompts} test prompts")
    logger.info(f"Pair-level: Pool={pool_mask.sum()}, Test={test_mask.sum()}")
    
    # Randomly flip half pairs for sklearn compatibility
    # P(y=1|z) = σ(θᵀz), P(y=0|-z) = σ(θᵀz) — equivalent BT likelihood
    rng = np.random.RandomState(data_config.seed)
    
    flip_pool = rng.binomial(1, 0.5, size=len(Z_pool_original))
    Z_pool = Z_pool_original.copy()
    Z_pool[flip_pool == 1] *= -1
    y_pool = np.ones(len(Z_pool))
    y_pool[flip_pool == 1] = 0
    
    flip_test = rng.binomial(1, 0.5, size=len(Z_test_original))
    Z_test = Z_test_original.copy()
    Z_test[flip_test == 1] *= -1
    y_test = np.ones(len(Z_test))
    y_test[flip_test == 1] = 0
    
    logger.info(f"Applied random flip: Pool y=1 frac={y_pool.mean():.2f}, "
                f"Test y=1 frac={y_test.mean():.2f}")
    
    return Z_pool, y_pool, Z_test, y_test, Z_pool_original, Z_test_original


def prepare_data_simple(
    data_config: DataConfig,
    emb_config: EmbeddingConfig,
    logger: logging.Logger,
    use_cache: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simplified version returning only (Z_pool, y_pool, Z_test, y_test).
    For backward compatibility with experiments that don't need Z_original.
    """
    Z_pool, y_pool, Z_test, y_test, _, _ = prepare_data(
        data_config, emb_config, logger, use_cache
    )
    return Z_pool, y_pool, Z_test, y_test
