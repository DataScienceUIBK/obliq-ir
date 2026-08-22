"""Evaluate a Sentence-Transformers checkpoint on OBLIQ-Bench.

Same metrics + same data I/O as `eval_obliq_dense.py`, but uses
`sentence_transformers.SentenceTransformer.encode` so it works on:
  - the base nvidia/llama-nv-embed-reasoning-3b model
  - LoRA-adapter checkpoints saved by our `train_obliq_llama_lora.py`
  - any other ST-format encoder
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, models

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_gen"))

from io_utils import iter_jsonl  # noqa: E402

TASKS = ["math", "twitter", "writing", "congress", "wildchat"]


def dcg(rels, k):
    s = 0.0
    for i, r in enumerate(rels[:k]):
        if r > 0:
            s += (2 ** r - 1) / math.log2(i + 2)
    return s


def ndcg_at_k(ranked_ids, qrels, k):
    rels = [qrels.get(d, 0) for d in ranked_ids[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal, k)
    return dcg(rels, k) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids, qrels, k):
    gold = {d for d, r in qrels.items() if r > 0}
    if not gold:
        return 0.0
    return len(set(ranked_ids[:k]) & gold) / len(gold)


def load_qrels(path):
    out = defaultdict(dict)
    if not path.exists():
        return {}
    with path.open() as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            if len(parts) == 4:
                qid, _, did, score = parts
            else:
                qid, did, score = parts
            try:
                out[str(qid)][str(did)] = int(float(score))
            except ValueError:
                continue
    return dict(out)


def load_excluded(path):
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {str(k): set(map(str, v or [])) for k, v in raw.items()}


def load_corpus(corpus_path):
    ids, texts = [], []
    for row in iter_jsonl(corpus_path):
        did = str(row.get("_id") or row.get("id") or row.get("doc_id") or "")
        text = (row.get("text") or row.get("content")
                or row.get("conversation") or row.get("transcript") or "")
        if did and text:
            ids.append(did)
            texts.append(text)
    return ids, texts


def load_queries(path):
    out = []
    for row in iter_jsonl(path):
        qid = str(row.get("_id") or row.get("id") or row.get("query_id"))
        text = row.get("text") or row.get("query") or row.get("question")
        if qid and text:
            out.append((qid, text))
    return out


def load_st_model(model_path: str, max_seq_length: int, device: str,
                  dtype: torch.dtype, base_model: str | None = None) -> SentenceTransformer:
    # If `base_model` is given, we treat `model_path` as a LoRA adapter directory
    # and load it on top of the base; otherwise we just load the ST checkpoint.
    if base_model:
        word = models.Transformer(
            base_model, max_seq_length=max_seq_length,
            model_args={"trust_remote_code": True, "dtype": dtype},
            tokenizer_args={"trust_remote_code": True},
            config_args={"trust_remote_code": True},
        )
        word.auto_model.load_adapter(model_path)
        pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
        norm = models.Normalize()
        m = SentenceTransformer(modules=[word, pool, norm], device=device)
    else:
        # Plain load (works for both base ST models and ST checkpoints with adapter)
        m = SentenceTransformer(
            model_path, device=device, trust_remote_code=True,
            model_kwargs={"dtype": dtype, "trust_remote_code": True},
            tokenizer_kwargs={"trust_remote_code": True},
            config_kwargs={"trust_remote_code": True},
        )
        m.max_seq_length = max_seq_length
    return m


def evaluate_task(task, model, args):
    obliq_root = ROOT / "outputs" / "obliq_local" / task
    corpus_path = obliq_root / "corpus.jsonl"
    queries_path = obliq_root / "queries.jsonl"
    if not corpus_path.exists() or not queries_path.exists():
        print(f"[{task}] SKIP (missing data)")
        return {}
    print(f"\n=== [{task}] ===")
    doc_ids, doc_texts = load_corpus(corpus_path)
    queries = load_queries(queries_path)
    print(f"[{task}] corpus={len(doc_ids)} queries={len(queries)}")

    qrels_gold = load_qrels(obliq_root / "qrels.tsv")
    qrels_pool = load_qrels(obliq_root / "qrels_pool.tsv")
    qrels_combined = {qid: dict(qrels_gold.get(qid, {})) for qid in qrels_gold}
    for qid, ds in qrels_pool.items():
        qrels_combined.setdefault(qid, {}).update(ds)
    excluded = load_excluded(obliq_root / "per_query_excluded_ids.json")

    t0 = time.time()
    doc_inputs = [args.passage_prefix + t for t in doc_texts]
    model.max_seq_length = args.max_doc_tokens
    doc_embs = model.encode(doc_inputs, batch_size=args.doc_batch_size,
                            convert_to_numpy=True, normalize_embeddings=False,
                            show_progress_bar=True)
    print(f"[{task}] doc encode took {time.time()-t0:.1f}s, shape={doc_embs.shape}")

    t1 = time.time()
    q_inputs = [args.query_prefix + q for _, q in queries]
    model.max_seq_length = args.max_query_tokens
    q_embs = model.encode(q_inputs, batch_size=args.query_batch_size,
                          convert_to_numpy=True, normalize_embeddings=False,
                          show_progress_bar=True)
    print(f"[{task}] query encode took {time.time()-t1:.1f}s, shape={q_embs.shape}")

    t2 = time.time()
    scores = q_embs @ doc_embs.T
    k = args.top_k
    topk_idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    row_idx = np.arange(scores.shape[0])[:, None]
    topk_scores = scores[row_idx, topk_idx]
    order = np.argsort(-topk_scores, axis=1)
    topk_idx = topk_idx[row_idx, order]
    print(f"[{task}] scoring + top-{k} took {time.time()-t2:.1f}s")

    qids = [qid for qid, _ in queries]
    accum = {k: [] for k in (
        "ndcg@10_gold", "ndcg@10_pool", "ndcg@50_gold", "ndcg@50_pool",
        "recall@10_gold", "recall@10_pool",
        "recall@50_gold", "recall@50_pool",
        "recall@100_gold", "recall@100_pool",
    )}
    for qi, qid in enumerate(qids):
        excluded_ids = excluded.get(qid, set())
        ranked = [doc_ids[idx] for idx in topk_idx[qi] if doc_ids[idx] not in excluded_ids]
        g = qrels_gold.get(qid, {})
        p = qrels_combined.get(qid, {}) or g
        for kk in (10, 50):
            accum[f"ndcg@{kk}_gold"].append(ndcg_at_k(ranked, g, kk))
            accum[f"ndcg@{kk}_pool"].append(ndcg_at_k(ranked, p, kk))
        for kk in (10, 50, 100):
            accum[f"recall@{kk}_gold"].append(recall_at_k(ranked, g, kk))
            accum[f"recall@{kk}_pool"].append(recall_at_k(ranked, p, kk))

    summary = {k: float(np.mean(v)) if v else 0.0 for k, v in accum.items()}
    summary["n_queries"] = len(queries)
    print(f"[{task}] {json.dumps(summary, indent=2)}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True,
                    help="ST checkpoint dir, or HF id (e.g. nvidia/llama-nv-embed-reasoning-3b)")
    ap.add_argument("--base_model", default=None,
                    help="If --model_path is a LoRA adapter dir, load this base first")
    ap.add_argument("--run_tag", default="run")
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--query_prefix", default="query: ")
    ap.add_argument("--passage_prefix", default="passage: ")
    ap.add_argument("--max_query_tokens", type=int, default=512)
    ap.add_argument("--max_doc_tokens", type=int, default=2048)
    ap.add_argument("--doc_batch_size", type=int, default=16)
    ap.add_argument("--query_batch_size", type=int, default=32)
    ap.add_argument("--top_k", type=int, default=100)
    ap.add_argument("--out_dir", default=str(ROOT / "outputs" / "eval_results"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = ap.parse_args()

    args.dtype_t = {"bf16": torch.bfloat16, "fp16": torch.float16,
                    "fp32": torch.float32}[args.dtype]
    print(f"[load] {args.model_path}  base={args.base_model}")
    model = load_st_model(args.model_path, args.max_doc_tokens, args.device,
                          args.dtype_t, args.base_model)
    print(f"[load] dim={model.get_sentence_embedding_dimension()}")

    os.makedirs(args.out_dir, exist_ok=True)
    all_results = {}
    for task in args.tasks:
        try:
            all_results[task] = evaluate_task(task, model, args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{task}] FAILED: {e}")
            all_results[task] = {"error": str(e)}

    out = Path(args.out_dir) / f"results_{args.run_tag}.json"
    out.write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote → {out}")


if __name__ == "__main__":
    main()
