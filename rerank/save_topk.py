"""Run v4 (or any ST checkpoint) retrieval and dump the top-K rankings per
query to a JSONL file per task, so a downstream reranker can consume them.

Output (one file per task) at <out_dir>/<task>_topk.jsonl, each line:
  {"qid": "...", "query": "...",
   "topk": [{"doc_id": "...", "score": 0.42, "text": "..."}, ...]}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, models

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_gen"))
sys.path.insert(0, str(ROOT / "eval"))

from io_utils import iter_jsonl  # noqa: E402
from eval_obliq_st import load_corpus, load_queries, load_st_model  # noqa: E402

TASKS = ["math", "twitter", "writing", "congress", "wildchat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--obliq_root", default=str(ROOT / "outputs" / "obliq_local"),
                    help="directory holding <task>/{corpus,queries}.jsonl "
                         "(as written by scripts/download_obliq_bench.py)")
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--query_prefix", default="query: ")
    ap.add_argument("--passage_prefix", default="passage: ")
    ap.add_argument("--max_query_tokens", type=int, default=512)
    ap.add_argument("--max_doc_tokens", type=int, default=2048)
    ap.add_argument("--doc_batch_size", type=int, default=16)
    ap.add_argument("--query_batch_size", type=int, default=32)
    ap.add_argument("--top_k", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = ap.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
             "fp32": torch.float32}[args.dtype]
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[load] {args.model_path}  base={args.base_model}")
    model = load_st_model(args.model_path, args.max_doc_tokens, args.device,
                          dtype, args.base_model)
    print(f"[load] dim={model.get_sentence_embedding_dimension()}")

    for task in args.tasks:
        obliq_root = Path(args.obliq_root) / task
        if not (obliq_root / "corpus.jsonl").exists():
            print(f"[{task}] SKIP - no corpus.jsonl under {obliq_root}")
            continue
        print(f"\n=== [{task}] ===")
        doc_ids, doc_texts = load_corpus(obliq_root / "corpus.jsonl")
        queries = load_queries(obliq_root / "queries.jsonl")
        print(f"[{task}] corpus={len(doc_ids)} queries={len(queries)}")

        # Encode
        t0 = time.time()
        model.max_seq_length = args.max_doc_tokens
        doc_embs = model.encode([args.passage_prefix + t for t in doc_texts],
                                batch_size=args.doc_batch_size, convert_to_numpy=True,
                                normalize_embeddings=False, show_progress_bar=True)
        print(f"[{task}] doc encode took {time.time()-t0:.1f}s, shape={doc_embs.shape}")

        t1 = time.time()
        model.max_seq_length = args.max_query_tokens
        q_embs = model.encode([args.query_prefix + q for _, q in queries],
                              batch_size=args.query_batch_size, convert_to_numpy=True,
                              normalize_embeddings=False, show_progress_bar=True)
        print(f"[{task}] query encode took {time.time()-t1:.1f}s, shape={q_embs.shape}")

        # Top-K
        scores = q_embs @ doc_embs.T
        k = args.top_k
        topk_idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
        row_idx = np.arange(scores.shape[0])[:, None]
        topk_scores = scores[row_idx, topk_idx]
        order = np.argsort(-topk_scores, axis=1)
        topk_idx = topk_idx[row_idx, order]
        topk_scores = topk_scores[row_idx, order]

        # Save
        out_path = Path(args.out_dir) / f"{task}_topk.jsonl"
        with out_path.open("w") as f:
            for qi, (qid, qtext) in enumerate(queries):
                topk = [{"doc_id": doc_ids[topk_idx[qi, j]],
                         "score": float(topk_scores[qi, j]),
                         "text": doc_texts[topk_idx[qi, j]]}
                        for j in range(k)]
                f.write(json.dumps({"qid": qid, "query": qtext, "topk": topk}) + "\n")
        print(f"[{task}] wrote {len(queries)} ranked rows → {out_path}")


if __name__ == "__main__":
    main()
