"""Frozen-encoder features for MultiPref (allenai/multipref).

Prompt + response, 512 tokens, masked mean pooling of the last hidden state, float16.
Output: results/multipref_feats_<encoder>.npz (pair differences and comparison ids).

Usage:
    python extract_multipref.py --gpu 0 [--encoder qwen] [--batch 32]
"""
import argparse
import os


ENCODERS = {"qwen": "Qwen/Qwen2.5-7B-Instruct",
            "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--encoder", default="qwen", choices=list(ENCODERS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--fix-bad", action="store_true",
                    help="recompute only non-finite embeddings, in bfloat16 "
                         "(fp16 overflows on a small fraction of texts)")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    ds = load_dataset("allenai/multipref")["train"]
    texts, meta = [], []
    for r in ds:
        for side in ("a", "b"):
            texts.append(r["text"] + " " + r[f"completion_{side}"])
        meta.append((r["comparison_id"], r["prompt_id"],
                     r["model_a"], r["model_b"]))
    n = len(texts)
    print(f"{n} texts ({len(meta)} pairs), encoder {args.encoder}")

    dtype = torch.bfloat16 if args.fix_bad else torch.float16
    tok = AutoTokenizer.from_pretrained(ENCODERS[args.encoder])
    model = AutoModel.from_pretrained(ENCODERS[args.encoder],
                                      torch_dtype=dtype,
                                      device_map="cuda:0")
    model.eval()

    lengths = [len(tok(t, truncation=True, max_length=512)["input_ids"])
               for t in texts]
    order = np.argsort(lengths)
    ckpt = f"results/multipref_emb_{args.encoder}_ckpt.npy"
    emb = (np.load(ckpt) if os.path.exists(ckpt)
           else np.full((n, model.config.hidden_size), np.nan, np.float32))
    if args.fix_bad:
        bad = ~np.isfinite(emb).all(axis=1)
        todo = [i for i in order if bad[i]]
    else:
        todo = [i for i in order if np.isnan(emb[i, 0])]
    print(f"{len(todo)} embeddings to compute")

    with torch.no_grad():
        for b0 in range(0, len(todo), args.batch):
            idx = todo[b0:b0 + args.batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt",
                      padding=True, truncation=True, max_length=512
                      ).to("cuda:0")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(1) / mask.sum(1)
            emb[idx] = pooled.float().cpu().numpy()
            if (b0 // args.batch) % args.ckpt_every == 0:
                np.save(ckpt, emb)
                print(f"  {b0 + len(idx)}/{len(todo)} "
                      f"(len<= {max(lengths[i] for i in idx)})", flush=True)
    np.save(ckpt, emb)

    z = emb[0::2] - emb[1::2]
    cid, pid, ma, mb = (np.array(x) for x in zip(*meta))
    out_path = f"results/multipref_feats_{args.encoder}.npz"
    np.savez_compressed(out_path, z=z.astype(np.float32), comparison_id=cid,
                        prompt_id=pid, model_a=ma, model_b=mb)
    print(f"wrote {out_path}  z shape {z.shape}")


if __name__ == "__main__":
    main()
