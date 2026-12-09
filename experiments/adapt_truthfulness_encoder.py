#!/usr/bin/env python
r"""Truthfulness-adapted features for the UltraFeedback tie experiment.

Trains a LoRA reward model (Qwen2.5-7B-Instruct, scalar head, Rao-Kupper ternary loss) on the truthfulness
labels of half of the history prompts, then embeds every completion with the adapted model. Pool and test
prompts are never used for training.

Steps:
    split    canonical prompt split  -> results/adapted_truthfulness/split_truthfulness.npz, rm_train_prompts.npy
    train    LoRA reward model       -> results/adapted_truthfulness/adapter/
    extract  completion embeddings   -> results/adapted_truthfulness/completions_{mean,last}.npy
    build    pair differences        -> results/uf_ternary_qwen_adapted_{mean,last}.npy

Then run the tie protocol on the adapted features:
    python run_uf_ties.py --axis truthfulness --feats results/uf_ternary_qwen_adapted_mean.npy \
        --split-file results/adapted_truthfulness/split_truthfulness.npz \
        --hist-exclude-file results/adapted_truthfulness/rm_train_prompts.npy --tag adapted_mean
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_arena55k_ties as A
from build_uf_ternary import ASPECTS, raw_index

SPLIT_SEED = A.SPLIT_SEED
RM_SPLIT_SEED = SPLIT_SEED + 11
OUT = os.path.join(HERE, "results", "adapted_truthfulness")
FEATS = os.path.join(HERE, "results", "uf_ternary_qwen.npy")
META = os.path.join(HERE, "results", "uf_ternary_qwen_meta.npz")
AXIS = "truthfulness"
MAX_LEN = 512
EXTRACT_BATCH = 32
SEP = "\n"                      # reward-model text format: prompt + SEP + response (lora_alloc_experiment.py)


def script_sha():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]


def sha1(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------------
def canonical_split(feats=FEATS, meta_path=META, axis=AXIS):
    """Replicates the block construction of run_uf_ties.py (relative tiny rule, no
    --max-prompts, no --hist-max-prompts): returns (pid array, part array) in the permuted group
    order, plus row counts for the comparison with the recorded run."""
    zm = np.load(feats, mmap_mode="r")
    meta = np.load(meta_path, allow_pickle=True)
    aspects = list(meta["aspects"]); ax = aspects.index(axis)
    lab = meta["labels"][:, ax].astype(int); pid = meta["prompt_ids"].astype(int)
    norms = np.empty(len(zm), np.float32)
    for a in range(0, len(zm), 50_000):
        blk = np.asarray(zm[a:a + 50_000]); norms[a:a + 50_000] = np.linalg.norm(blk, axis=1)
    finite = np.isfinite(norms)
    med = float(np.median(norms[finite & (norms > 0)]))
    tiny_all = finite & (norms <= 0.01 * med)
    keep = (lab != 9) & finite & ~tiny_all
    ph = pid[keep].astype(str)
    groups = np.unique(ph)
    gperm = np.random.RandomState(SPLIT_SEED).permutation(len(groups))
    n_h, n_p = int(0.3 * len(groups)), int(0.5 * len(groups))
    gp = groups[gperm]
    part = np.array(["hist" if i < n_h else "pool" if i < n_h + n_p else "test" for i in range(len(gp))])
    gset = dict(zip(gp, part))
    rows = np.array([gset[g] for g in ph])
    counts = {s: int((rows == s).sum()) for s in ("hist", "pool", "test")}
    return gp.astype(int), part, dict(n_rows_kept=int(keep.sum()), n_groups=int(len(groups)),
                                      median_norm=med, rows=counts)


def cmd_split(args):
    os.makedirs(OUT, exist_ok=True)
    pids, part, info = canonical_split()
    hist = pids[part == "hist"]
    perm = np.random.RandomState(RM_SPLIT_SEED).permutation(len(hist))
    rm_train = np.sort(hist[perm[: len(hist) // 2]])
    np.savez(os.path.join(OUT, "split_truthfulness.npz"), pid=pids, part=part)
    np.save(os.path.join(OUT, "rm_train_prompts.npy"), rm_train)
    rec = dict(axis=AXIS, split_seed=SPLIT_SEED, rm_split_seed=RM_SPLIT_SEED, n_prompts=int(len(pids)),
               n_hist_prompts=int(len(hist)), n_rm_train_prompts=int(len(rm_train)),
               n_estimate_prompts=int(len(hist) - len(rm_train)),
               n_pool_prompts=int((part == "pool").sum()), n_test_prompts=int((part == "test").sum()),
               rows=info["rows"], n_rows_kept=info["n_rows_kept"], median_norm=info["median_norm"],
               feats=FEATS, feats_sha256=hashlib.sha256(open(FEATS, "rb").read(1 << 24)).hexdigest()[:16],
               script_sha256=script_sha(), generated=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    json.dump(rec, open(os.path.join(OUT, "split_info.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1), flush=True)


# ----------------------------------------------------------------------------------------------
def replay():
    """Loader replay of build_uf_ternary.py: pid -> prompt text, and the raw completion index."""
    import logging
    from datasets import load_dataset
    from config import get_full_config
    import data_loader as dl
    log = logging.getLogger("adapt_truthfulness"); logging.basicConfig(level=logging.INFO)
    cfg = get_full_config(); cfg.data.name = "openbmb/UltraFeedback"
    pairs, pid_loader = dl.load_dataset_pairs(cfg.data, log)
    pid_loader = np.asarray(pid_loader)
    prompt_of = {}
    for row, p in enumerate(pairs):
        prompt_of.setdefault(int(pid_loader[row]), p["prompt"])
    ds = load_dataset("openbmb/UltraFeedback", split="train")
    idx, conflicts = raw_index(ds)
    print(f"replay: {len(pairs)} loader pairs, {len(prompt_of)} prompts; raw index {len(idx)} prompts, "
          f"{conflicts} conflicting duplicate completions", flush=True)
    return prompt_of, idx


def scored_completions(comp):
    """[(text, model, overall, ratings)] for completions with an overall score."""
    return [(t, rec[0], rec[1], rec[2]) for t, rec in comp.items() if rec[1] is not None]


def rk_ternary_nll(xi, y, a):
    """Rao-Kupper (eq. (1)) negative log-likelihood in torch; a = log(nu - 1)."""
    import torch
    ln = torch.nn.functional.softplus(a)                 # log nu, nu = 1 + exp(a)
    lp = xi - torch.logaddexp(ln, xi)                    # log P(+)
    lm = -torch.logaddexp(torch.zeros_like(xi), xi + ln)  # log P(-)
    l0 = a + torch.logaddexp(torch.log(torch.tensor(2.0, device=xi.device)), a) + xi \
        - torch.logaddexp(ln, xi) - torch.logaddexp(torch.zeros_like(xi), xi + ln)   # log P(0)
    ll = torch.where(y == 1, lp, torch.where(y == -1, lm, l0))
    return -ll.mean()


def cmd_train(args):
    import torch
    import lora_alloc_experiment as L
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    V = args.variant
    rm_train = set(int(x) for x in np.load(os.path.join(OUT, "rm_train_prompts.npy")))
    split = np.load(os.path.join(OUT, "split_truthfulness.npz"), allow_pickle=True)
    est = sorted(int(p) for p, s in zip(split["pid"], split["part"]) if s == "hist" and int(p) not in rm_train)
    prompt_of, idx = replay()
    ax = ASPECTS.index(AXIS)

    def pairs_of(pids):
        ex = []
        for pid in pids:
            prompt = prompt_of.get(int(pid))
            if prompt is None:
                continue
            items = scored_completions(idx.get(prompt, {}))
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    ra, rb = items[i][3][ax], items[j][3][ax]
                    if ra is None or rb is None:
                        continue
                    ex.append((prompt + SEP + items[i][0], prompt + SEP + items[j][0], int(np.sign(ra - rb))))
        return ex

    ex = pairs_of(sorted(rm_train))
    if args.loss == "bt":            # Bradley-Terry on decisive pairs only (the recipe of the capacity check)
        ex = [e for e in ex if e[2] != 0]
    y_all = np.array([e[2] for e in ex])
    print(f"train pairs {len(ex)} from {len(rm_train)} prompts; tie fraction {(y_all == 0).mean():.3f}; "
          f"+ {(y_all == 1).mean():.3f}; - {(y_all == -1).mean():.3f}", flush=True)
    if args.dry_run:
        ex_est = pairs_of(est)
        print(f"dry run: estimate-half pairs {len(ex_est)} from {len(est)} prompts; stopping before the model", flush=True)
        return
    device = "cuda"
    model, tok = L.make_model("qwen", args.seed, device)
    a = torch.nn.Parameter(torch.tensor(float(np.log(args.nu_init - 1.0)), device=device))
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": L.LR},
                             {"params": [a], "lr": args.nu_lr}])
    rng = np.random.RandomState(args.seed)
    n_pairs = L.SEQ_BATCH // 2
    model.train()
    t0 = time.time(); run_loss = []; step = 0
    for ep in range(args.epochs):
        order = rng.permutation(len(ex))
        for i in range(0, len(order), n_pairs):
            rows = [ex[r] for r in order[i:i + n_pairs]]
            texts = [r[0] for r in rows] + [r[1] for r in rows]
            b = tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            r = model(**b).logits.squeeze(-1)
            k = len(rows)
            xi = r[:k] - r[k:]
            y = torch.tensor([r_[2] for r_ in rows], device=device)
            if args.loss == "bt":
                loss = -torch.nn.functional.logsigmoid(xi.float() * y.float()).mean()
            else:
                loss = rk_ternary_nll(xi.float(), y, a)
            loss.backward()
            opt.step(); opt.zero_grad()
            run_loss.append(float(loss)); step += 1
            if step % 500 == 0:
                el = time.time() - t0; tot = args.epochs * int(np.ceil(len(ex) / n_pairs))
                print(f"step {step}/{tot} loss {np.mean(run_loss[-500:]):.4f} nu {1 + float(torch.exp(a)):.3f} "
                      f"[{el/60:.1f} min, eta {el/step*(tot-step)/60:.1f} min]", flush=True)
    train_s = time.time() - t0
    nu_hat = 1 + float(torch.exp(a))
    adir = os.path.join(OUT, "adapter" + V); os.makedirs(adir, exist_ok=True)
    model.save_pretrained(adir)
    # sanity: decisive-pair accuracy and tie fraction of the head's own margins on a sample of the
    # estimate half (never trained on); the protocol's calibration is separate from this number
    ex_est = pairs_of(est)
    samp = np.random.RandomState(1).choice(len(ex_est), min(2000, len(ex_est)), replace=False)
    sa = L.scores_for(model, tok, [ex_est[i][0] for i in samp], device, bs=L.EVAL_BATCH)
    sb = L.scores_for(model, tok, [ex_est[i][1] for i in samp], device, bs=L.EVAL_BATCH)
    ye = np.array([ex_est[i][2] for i in samp]); dec = ye != 0
    pacc = float(np.mean((sa[dec] > sb[dec]) == (ye[dec] > 0)))
    rec = dict(axis=AXIS, n_train_pairs=int(len(ex)), n_train_prompts=int(len(rm_train)),
               tie_fraction_train=float((y_all == 0).mean()), epochs=args.epochs, seed=args.seed,
               lora=dict(r=L.LORA_R, alpha=L.LORA_ALPHA, lr=L.LR, seq_batch=L.SEQ_BATCH, max_len=MAX_LEN,
                         model=L.MODEL_OF["qwen"], text_format="prompt + '\\n' + response"),
               loss_type=args.loss, variant=V, nu_init=args.nu_init, nu_lr=args.nu_lr, nu_learned=nu_hat, loss_last500=float(np.mean(run_loss[-500:])),
               train_seconds=round(train_s, 1), estimate_half_sample=dict(n=int(len(samp)), decisive_pacc=pacc,
               tie_fraction=float((ye == 0).mean())), script_sha256=script_sha(),
               generated=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    json.dump(rec, open(os.path.join(OUT, f"train_info{V}.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1), flush=True)


# ----------------------------------------------------------------------------------------------
def cmd_extract(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import lora_alloc_experiment as L
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    V = args.variant
    split = np.load(os.path.join(OUT, "split_truthfulness.npz"), allow_pickle=True)
    pids = split["pid"].astype(int)
    prompt_of, idx = replay()
    keys, texts = [], []
    for pid in pids:
        prompt = prompt_of.get(int(pid))
        if prompt is None:
            continue
        for t, m, s, rt in scored_completions(idx.get(prompt, {})):
            keys.append([int(pid), sha1(t)]); texts.append(prompt + SEP + t)
    n = len(texts)
    print(f"{n} completions of {len(pids)} prompts", flush=True)
    if args.dry_run:
        print("dry run: stopping before the model", flush=True); return
    tok = AutoTokenizer.from_pretrained(L.MODEL_OF["qwen"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(L.MODEL_OF["qwen"], num_labels=1,
                                                              torch_dtype=torch.bfloat16)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, os.path.join(OUT, "adapter" + V)).to("cuda").eval()
    inner = model.base_model.model.model          # Qwen2Model with the LoRA layers inside
    H = inner.config.hidden_size
    mean_out = np.zeros((n, H), np.float32); last_out = np.zeros((n, H), np.float32)
    lengths = np.array([len(t) for t in texts]); order = np.argsort(lengths, kind="stable")
    t0 = time.time(); done = 0
    left = (tok.padding_side == "left")
    with torch.no_grad():
        for bi, start in enumerate(range(0, n, args.batch_size)):
            ids = order[start:start + args.batch_size]
            enc = tok([texts[i] for i in ids], return_tensors="pt", truncation=True, max_length=MAX_LEN,
                      padding=True).to("cuda")
            h = inner(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            if left:
                li = torch.full((len(ids),), h.shape[1] - 1, device=h.device)
            else:
                li = (enc["attention_mask"].sum(1) - 1).clamp(min=0)
            last = h[torch.arange(len(ids), device=h.device), li]
            mean_out[ids] = pooled.cpu().numpy(); last_out[ids] = last.cpu().numpy()
            done += len(ids)
            if bi % 100 == 0:
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{n} {rate:.0f} seq/s eta {(n - done)/max(rate, 1e-9)/60:.1f} min", flush=True)
    assert np.isfinite(mean_out).all() and np.isfinite(last_out).all(), "non-finite embeddings"
    np.save(os.path.join(OUT, f"completions_mean{V}.npy"), mean_out)
    np.save(os.path.join(OUT, f"completions_last{V}.npy"), last_out)
    json.dump(keys, open(os.path.join(OUT, f"completion_keys{V}.json"), "w"))
    json.dump(dict(n=n, hidden=H, padding_side=tok.padding_side, max_len=MAX_LEN, batch=args.batch_size,
                   seconds=round(time.time() - t0, 1), script_sha256=script_sha(),
                   generated=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())),
              open(os.path.join(OUT, f"extract_info{V}.json"), "w"), indent=1)
    print("extract done", flush=True)


# ----------------------------------------------------------------------------------------------
def cmd_build(args):
    meta = np.load(META, allow_pickle=True)
    pid = meta["prompt_ids"].astype(int); gap = meta["overall_gap"].astype(float); labels = meta["labels"].astype(int)
    models = meta["models"]; aspects = list(meta["aspects"])
    assert aspects == list(ASPECTS), (aspects, ASPECTS)
    V = args.variant
    prompt_of, idx = replay()
    keys = json.load(open(os.path.join(OUT, f"completion_keys{V}.json")))
    key_row = {(int(k[0]), k[1]): i for i, k in enumerate(keys)}
    n = len(pid)
    rows_ab = np.full((n, 2), -1, np.int64)
    stats = dict(rows=n, resolved=0, no_prompt=0, no_candidates=0, ambiguous=0, label_mismatch=0, gap_mismatch=0)

    def lab_of(ra, rb):
        return [9 if (x is None or z is None) else (1 if x > z else (-1 if x < z else 0)) for x, z in zip(ra, rb)]

    for r in range(n):
        prompt = prompt_of.get(int(pid[r]))
        if prompt is None:
            stats["no_prompt"] += 1; continue
        items = scored_completions(idx.get(prompt, {}))
        ca = [it for it in items if str(it[1]) == str(models[r][0])]
        cb = [it for it in items if str(it[1]) == str(models[r][1])]
        cands = [(x, z) for x in ca for z in cb if x[0] != z[0]
                 and abs((x[2] - z[2]) - gap[r]) < 1e-6 and lab_of(x[3], z[3]) == labels[r].tolist()]
        if not ca or not cb:
            stats["no_candidates"] += 1; continue
        if len(cands) == 0:
            # model names matched but the ratings do not reproduce the recorded row
            loose = [(x, z) for x in ca for z in cb if x[0] != z[0]]
            if any(abs((x[2] - z[2]) - gap[r]) >= 1e-6 for x, z in loose):
                stats["gap_mismatch"] += 1
            else:
                stats["label_mismatch"] += 1
            continue
        if len(cands) > 1 and len({(sha1(x[0]), sha1(z[0])) for x, z in cands}) > 1:
            stats["ambiguous"] += 1; continue
        x, z = cands[0]
        ia = key_row.get((int(pid[r]), sha1(x[0]))); ib = key_row.get((int(pid[r]), sha1(z[0])))
        if ia is None or ib is None:
            stats["no_candidates"] += 1; continue
        rows_ab[r] = (ia, ib); stats["resolved"] += 1
    print(json.dumps(stats), flush=True)
    ok = rows_ab[:, 0] >= 0
    for pooling in ("mean", "last"):
        E = np.load(os.path.join(OUT, f"completions_{pooling}{V}.npy"), mmap_mode="r")
        Z = np.zeros((n, E.shape[1]), np.float32)
        for a in range(0, n, 20_000):
            sl = slice(a, min(n, a + 20_000)); m = ok[sl]
            ia = rows_ab[sl][m, 0]; ib = rows_ab[sl][m, 1]
            blk = np.zeros((sl.stop - sl.start, E.shape[1]), np.float32)
            blk[m] = np.asarray(E[ia]) - np.asarray(E[ib])
            Z[sl] = blk
        out = os.path.join(HERE, "results", f"uf_ternary_qwen_adapted{V}_{pooling}.npy")
        np.save(out, Z)
        nz = int((np.linalg.norm(Z, axis=1) == 0).sum())
        print(f"{out}: {n} rows, {nz} zero rows (unresolved {int((~ok).sum())}; the rest identical texts)", flush=True)
    json.dump(dict(stats=stats, script_sha256=script_sha(), meta=META,
                   generated=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())),
              open(os.path.join(OUT, f"build_info{V}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    t = sub.add_parser("train"); t.add_argument("--gpu", default="0"); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=1); t.add_argument("--nu-init", type=float, default=2.5)
    t.add_argument("--nu-lr", type=float, default=1e-2)
    t.add_argument("--dry-run", action="store_true")
    t.add_argument("--loss", choices=("rk", "bt"), default="rk", help="rk: Rao-Kupper ternary with learned nu (primary); bt: Bradley-Terry on decisive pairs")
    t.add_argument("--variant", default="", help="suffix for all artefacts (e.g. _bt)")
    e = sub.add_parser("extract"); e.add_argument("--gpu", default="0"); e.add_argument("--batch-size", type=int, default=EXTRACT_BATCH)
    e.add_argument("--dry-run", action="store_true")
    e.add_argument("--variant", default="")
    b = sub.add_parser("build"); b.add_argument("--variant", default="")
    args = ap.parse_args()
    {"split": cmd_split, "train": cmd_train, "extract": cmd_extract, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
