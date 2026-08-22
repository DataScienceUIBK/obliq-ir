"""Mine stylometric positives for the writing corpus using a frozen LUAR teacher.

For each writing corpus doc D_i:
  1. Encode D_i with LUAR-MUD
  2. Find top-K LUAR-most-similar OTHER writing corpus docs
  3. Emit training rows: (query=D_i_text, pos_text=neighbor_text, neg=random other-docs)

HONEST: never touches qrels.tsv. LUAR is pretrained on Reddit Million User Dataset
(authorship contrastive); we use it as a frozen feature extractor to identify
which corpus docs share stylistic/authorial properties.

Output: outputs/queries/writing.luar_positives.jsonl  (shape compatible with
assemble_training_mix.py: {doc_id, query, pos_text, neg})
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from io_utils import load_corpus  # noqa


def encode_luar(model, tokenizer, texts, max_len, batch_size, device):
    out = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        toks = tokenizer(batch, padding=True, truncation=True,
                         max_length=max_len, return_tensors="pt")
        input_ids = toks["input_ids"].unsqueeze(1).to(device)
        attn = toks["attention_mask"].unsqueeze(1).to(device)
        with torch.no_grad():
            emb = model(input_ids, attn)
        out.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_model", default="rrivera1849/LUAR-MUD")
    ap.add_argument("--task", default="writing")
    ap.add_argument("--positives_per_anchor", type=int, default=3,
                    help="how many LUAR-nearest neighbors to use as positives per anchor doc")
    ap.add_argument("--num_neg", type=int, default=4)
    ap.add_argument("--max_chars", type=int, default=2500)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    obliq = ROOT / "outputs" / "obliq_local" / args.task
    out_path = ROOT / "outputs" / "queries" / f"{args.task}.luar_positives.jsonl"

    print(f"[load] teacher={args.teacher_model}")
    tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.teacher_model, trust_remote_code=True).to(args.device)

    doc_ids, doc_texts = load_corpus(obliq / "corpus.jsonl")
    short_texts = [t[:args.max_chars] for t in doc_texts]
    print(f"[{args.task}] corpus={len(doc_ids)}")

    print(f"[encode] {len(doc_ids)} docs with LUAR")
    embs = encode_luar(model, tok, short_texts, args.max_len, args.batch_size, args.device)
    print(f"[encode] emb shape={embs.shape}")

    # Pairwise cosine (L2-normalized → dot product)
    # Process in chunks to save RAM
    print(f"[mine] computing top-{args.positives_per_anchor + 5} per doc")
    N = embs.shape[0]
    BATCH = 256
    top_neighbors = np.zeros((N, args.positives_per_anchor), dtype=np.int64)
    for s in range(0, N, BATCH):
        e = min(s + BATCH, N)
        sims = embs[s:e] @ embs.T  # (B, N)
        # Mask self
        for i in range(e - s):
            sims[i, s + i] = -1e9
        # Argpartition for top-K
        K = args.positives_per_anchor
        idx = np.argpartition(-sims, K, axis=1)[:, :K]
        for i in range(e - s):
            top_neighbors[s + i] = idx[i][np.argsort(-sims[i, idx[i]])]
        if (s // BATCH) % 20 == 0:
            print(f"[mine] {e}/{N}")

    rng = random.Random(42)
    out_rows = []
    all_ids = list(range(N))
    for i, did in enumerate(doc_ids):
        anchor = short_texts[i]
        if len(anchor) < 30:
            continue
        for j_idx in top_neighbors[i]:
            j = int(j_idx)
            pos = short_texts[j]
            if len(pos) < 30:
                continue
            # Sample negatives: random docs NOT among top-50 LUAR neighbors
            neg_pool = [k for k in rng.sample(all_ids, 200) if k != i and k != j]
            negs = []
            for cand in neg_pool:
                if len(negs) >= args.num_neg:
                    break
                if len(short_texts[cand]) >= 30:
                    negs.append(short_texts[cand])
            if len(negs) < args.num_neg:
                continue
            out_rows.append({
                "doc_id": did,
                "neighbor_doc_id": doc_ids[j],
                "query": anchor,
                "pos_text": pos,
                "neg": negs,
                "task": args.task,
                "source": "luar_positives",
            })

    rng.shuffle(out_rows)
    with out_path.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"[write] {len(out_rows)} rows → {out_path}")


if __name__ == "__main__":
    main()
