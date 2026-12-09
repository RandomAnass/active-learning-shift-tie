r"""LoRA reward models trained on the label sets selected by the allocation arms.

Reads the selections dumped by exp_alloc_design.py --dump-selections, trains one LoRA reward model per set
(Qwen2.5-7B-Instruct, scalar head, Bradley-Terry loss, one epoch) and reports q-weighted test accuracy.

Usage:
    python lora_alloc_experiment.py --cell shp_qwen --dumps dumps --arms q_prop pool_prop margin design \
        --gpu 0 --out results/lora_shp_qwen.jsonl
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

MODEL_OF = {"qwen": "Qwen/Qwen2.5-7B-Instruct"}
DATASET_OF = {"shp_qwen": ("shp", "qwen"), "uf_qwen": ("uf", "qwen"),
              "hh_qwen": ("hh", "qwen")}   # HH-RLHF, same corpus builder (alignment asserted per run)
MAX_LEN = 512
LORA_R = 16
LORA_ALPHA = 32
LR = 1e-4
SEQ_BATCH = 8
EVAL_BATCH = 32
MIN_SOURCE_TEST = 150


def build_corpus(cell):
    """Rebuild raw texts in cached-feature order and the post-drop keep mask.

    Returns (texts_chosen, texts_rejected, src, pid) aligned to the KEPT
    feature rows, exactly as protocol.load_cell aligns them.
    """
    import protocol as P
    from config import Config
    from data_loader import (get_cache_path, get_meta_path,
                             load_cached_features, load_dataset_pairs)
    ds, enc = DATASET_OF[cell]
    logger = logging.getLogger("lora")
    cfg = Config()
    cfg.data.name = P.DATASET_NAMES[ds]
    cfg.embedding.model_type = enc
    pairs, _ = load_dataset_pairs(cfg.data, logger)
    Z, _, _ = load_cached_features(get_cache_path(cfg.data, cfg.embedding), logger)
    assert len(pairs) == len(Z), (len(pairs), len(Z))
    keep = np.isfinite(Z).all(axis=1) & (np.linalg.norm(Z, axis=1) > 0)
    meta = np.load(get_meta_path(cfg.data, cfg.embedding), allow_pickle=True)
    sk = meta["strat_key_json"]
    arr = json.loads(sk.item() if sk.ndim == 0 else str(sk))
    field = P.SOURCE_FIELD[ds]
    src_all = np.array([str(x.get(field, "")) for x in arr])
    pid_all = meta["prompt_ids"]
    kept = np.flatnonzero(keep)
    chosen = [pairs[i]["prompt"] + "\n" + pairs[i]["response_w"] for i in kept]
    rejected = [pairs[i]["prompt"] + "\n" + pairs[i]["response_l"] for i in kept]
    del Z
    return chosen, rejected, src_all[kept], pid_all[kept]


def make_model(enc, seed, device):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_OF[enc])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_OF[enc], num_labels=1, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      modules_to_save=["score"], task_type="SEQ_CLS")
    model = get_peft_model(model, lcfg)
    return model.to(device), tok


def scores_for(model, tok, texts, device, bs=SEQ_BATCH):
    import torch
    out = np.empty(len(texts), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            out[i:i + bs] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
    return out


def run_one(corpus, enc, dump, arm, seed, device, epochs):
    import torch
    chosen, rejected, src, pid = corpus
    train_idx = np.concatenate([dump["fit1"], dump[f"arm_{arm}"]])
    # alignment proof: dumped prompt ids must equal the rebuilt corpus's
    assert np.array_equal(pid[dump["fit1"]], dump["pid_fit1"]), "pid mismatch"
    assert np.array_equal(pid[dump[f"arm_{arm}"]], dump[f"pid_{arm}"]), "pid mismatch"
    model, tok = make_model(enc, seed, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR)
    rng = np.random.RandomState(seed)
    n_pairs = SEQ_BATCH // 2
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        order = rng.permutation(len(train_idx))
        for i in range(0, len(order), n_pairs):
            rows = train_idx[order[i:i + n_pairs]]
            texts = [chosen[r] for r in rows] + [rejected[r] for r in rows]
            b = tok(texts, truncation=True, max_length=MAX_LEN, padding=True,
                    return_tensors="pt").to(device)
            r = model(**b).logits.squeeze(-1)
            k = len(rows)
            loss = -torch.nn.functional.logsigmoid(r[:k] - r[k:]).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
    train_s = time.time() - t0
    test = dump["test"]
    qk = [str(x) for x in dump["q_keys"]]
    qv = dump["q_vals"]
    src_test = src[test]
    # score only test rows that enter the q-weighted metric: sources with
    # positive deployment weight and at least MIN_SOURCE_TEST test rows,
    # the same condition the metric loop applies, so results are unchanged
    keep_src = [k for k, w in zip(qk, qv)
                if w > 0 and (src_test == k).sum() >= MIN_SOURCE_TEST]
    sel = np.flatnonzero(np.isin(src_test, keep_src))
    rc = scores_for(model, tok, [chosen[test[i]] for i in sel], device,
                    bs=EVAL_BATCH)
    rr = scores_for(model, tok, [rejected[test[i]] for i in sel], device,
                    bs=EVAL_BATCH)
    correct = rc > rr
    src_sel = src_test[sel]
    acc_q = wsum = 0.0
    per = {}
    for kname, w in zip(qk, qv):
        if kname not in keep_src or w <= 0:
            continue
        m = src_sel == kname
        a = float(correct[m].mean())
        per[kname] = a
        acc_q += w * a
        wsum += w
    del model
    torch.cuda.empty_cache()
    return dict(arm=arm, seed=int(seed), q_acc=acc_q / max(wsum, 1e-12),
                per_source=per, n_train=int(len(train_idx)),
                train_seconds=round(train_s, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(DATASET_OF))
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--arms", nargs="+",
                    default=["q_prop", "pool_prop", "margin", "design"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-lam", type=float, default=None)
    ap.add_argument("--only-seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()
    assert "pool_iw" not in args.arms, (
        "pool_iw needs weighted fitting; this script has no IW path and its "
        "dump indices duplicate pool_prop")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    logging.basicConfig(level=logging.INFO)
    _, enc = DATASET_OF[args.cell]
    corpus = build_corpus(args.cell)
    print(f"corpus rebuilt: {len(corpus[0])} kept pairs", flush=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue          # torn line from a killed writer
            done.add((r.get("cell"), r["config"], r["arm"], r["seed"]))
    dumps = sorted(Path(args.dumps).glob("sel_*.npz"))
    for df in dumps:
        dump = np.load(df, allow_pickle=True)
        cfg_name = df.stem.replace("sel_", "")
        lam = float(cfg_name.split("_lam")[1].split("_s")[0])
        if args.only_lam is not None and abs(lam - args.only_lam) > 1e-9:
            continue
        seed = int(cfg_name.split("_s")[-1])
        if args.only_seeds is not None and seed not in args.only_seeds:
            continue
        for arm in args.arms:
            if (args.cell, cfg_name, arm, seed) in done:
                continue
            row = run_one(corpus, enc, dump, arm, seed, "cuda", args.epochs)
            row["config"] = cfg_name
            row["cell"] = args.cell
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{cfg_name} {arm} s{seed}: q_acc {row['q_acc']:.4f} "
                  f"[{row['train_seconds']}s]", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
