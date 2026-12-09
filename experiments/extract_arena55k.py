"""Frozen-encoder features for Arena-55k (lmarena-ai/arena-human-preference-55k).

Prompt and response turns joined by spaces, 512 tokens, masked mean pooling of the last hidden state, bfloat16.

Usage:
    python extract_arena55k.py --gpu 0 [--batch 32]
"""
import argparse
import json
import os


ENC = "Qwen/Qwen2.5-7B-Instruct"


def turns(s):
    try:
        v = json.loads(s)
        return " ".join(str(t) for t in v if t) if isinstance(v, list) else str(v)
    except Exception:
        return str(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=100)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    ds = load_dataset("lmarena-ai/arena-human-preference-55k")["train"]
    texts, meta = [], []
    for r in ds:
        p = turns(r["prompt"])
        for side in ("a", "b"):
            texts.append(p + " " + turns(r[f"response_{side}"]))
        y = 1 if r["winner_model_a"] else (-1 if r["winner_model_b"] else 0)
        meta.append((r["id"], r["model_a"], r["model_b"], y))
    n = len(texts)
    print(f"{n} texts ({len(meta)} pairs)")

    tok = AutoTokenizer.from_pretrained(ENC)
    model = AutoModel.from_pretrained(ENC, torch_dtype=torch.bfloat16,
                                      device_map="cuda:0")
    model.eval()
    lengths = [len(tok(t, truncation=True, max_length=512)["input_ids"])
               for t in texts]
    order = np.argsort(lengths)
    ckpt = "results/arena55k_emb_qwen_ckpt.npy"
    emb = (np.load(ckpt) if os.path.exists(ckpt)
           else np.full((n, model.config.hidden_size), np.nan, np.float32))
    todo = [i for i in order if not np.isfinite(emb[i]).all()]
    print(f"{len(todo)} embeddings to compute")

    with torch.no_grad():
        for b0 in range(0, len(todo), args.batch):
            idx = todo[b0:b0 + args.batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt",
                      padding=True, truncation=True, max_length=512
                      ).to("cuda:0")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            emb[idx] = ((out * mask).sum(1) / mask.sum(1)).float().cpu().numpy()
            if (b0 // args.batch) % args.ckpt_every == 0:
                np.save(ckpt, emb)
                print(f"  {b0 + len(idx)}/{len(todo)}", flush=True)
    np.save(ckpt, emb)

    z = emb[0::2] - emb[1::2]
    pid, ma, mb, y = (np.array(x) for x in zip(*meta))
    np.savez_compressed("results/arena55k_feats_qwen.npz",
                        z=z.astype(np.float32), pair_id=pid, model_a=ma,
                        model_b=mb, y=y.astype(np.int8))
    print(f"wrote results/arena55k_feats_qwen.npz  z {z.shape}")


if __name__ == "__main__":
    main()
