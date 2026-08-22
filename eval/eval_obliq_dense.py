"""Evaluate a single-vector dense retriever on OBLIQ-Bench (matches the
recipe used by `nvidia/llama-nv-embed-reasoning-3b`):

  - HF AutoModel (trust_remote_code=True if the model needs it)
  - tokenize ``query: <text>`` and ``passage: <text>``
  - average-pool over the attention mask
  - L2-normalize
  - cosine similarity via Q @ D.T

We compute the same Gold/Pooled NDCG and Recall metrics as
``eval_obliq.py``. No PLAID, no late interaction — pure dense.

Example:
  TRAIN_PY eval/eval_obliq_dense.py \
      --model_path nvidia/llama-nv-embed-reasoning-3b \
      --run_tag nv_embed_zs \
      --tasks math twitter writing congress wildchat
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
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_gen"))

from io_utils import iter_jsonl  # noqa: E402


TASKS = ["math", "twitter", "writing", "congress", "wildchat"]


# ----------------------------------------------------------------------
# Pooling (matches nvidia/llama-nv-embed-reasoning-3b card exactly)
# ----------------------------------------------------------------------
def average_pool(last_hidden_states: torch.Tensor,
                 attention_mask: torch.Tensor) -> torch.Tensor:
    masked = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    summed = masked.sum(dim=1)
    counts = attention_mask.sum(dim=1)[..., None].clamp(min=1)
    emb = summed / counts
    return F.normalize(emb, dim=-1)


# ----------------------------------------------------------------------
# IR metrics
# ----------------------------------------------------------------------
def dcg(rels: list[int], k: int) -> float:
    s = 0.0
    for i, r in enumerate(rels[:k]):
        if r > 0:
            s += (2 ** r - 1) / math.log2(i + 2)
    return s


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int) -> float:
    rels = [qrels.get(d, 0) for d in ranked_ids[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal, k)
    return dcg(rels, k) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int) -> float:
    gold = {d for d, r in qrels.items() if r > 0}
    if not gold:
        return 0.0
    return len(set(ranked_ids[:k]) & gold) / len(gold)


# ----------------------------------------------------------------------
# Data I/O (same as eval_obliq.py)
# ----------------------------------------------------------------------
def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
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


def load_excluded(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {str(k): set(map(str, v or [])) for k, v in raw.items()}


def load_corpus(corpus_path: Path) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    for row in iter_jsonl(corpus_path):
        did = str(row.get("_id") or row.get("id") or row.get("doc_id") or "")
        text = (row.get("text") or row.get("content")
                or row.get("conversation") or row.get("transcript") or "")
        if did and text:
            ids.append(did)
            texts.append(text)
    return ids, texts


def load_queries(path: Path) -> list[tuple[str, str]]:
    out = []
    for row in iter_jsonl(path):
        qid = str(row.get("_id") or row.get("id") or row.get("query_id"))
        text = row.get("text") or row.get("query") or row.get("question")
        if qid and text:
            out.append((qid, text))
    return out


# ----------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------
@torch.inference_mode()
def encode_batch(model, tokenizer, texts: list[str], prefix: str,
                 batch_size: int, max_length: int, device: str,
                 dtype: torch.dtype) -> np.ndarray:
    out = []
    iter_ = tqdm(range(0, len(texts), batch_size),
                 desc=f"encode {prefix}", total=(len(texts) + batch_size - 1) // batch_size)
    for i in iter_:
        chunk = [prefix + t for t in texts[i:i + batch_size]]
        batch = tokenizer(chunk, padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(device)
        h = model(**batch).last_hidden_state.to(dtype)
        emb = average_pool(h, batch["attention_mask"])
        out.append(emb.float().cpu().numpy())
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------
# Per-task eval
# ----------------------------------------------------------------------
def evaluate_task(task: str, model, tokenizer, args) -> dict:
    obliq_root = ROOT / "outputs" / "obliq_local" / task
    corpus_path = obliq_root / "corpus.jsonl"
    queries_path = obliq_root / "queries.jsonl"
    if not corpus_path.exists() or not queries_path.exists():
        print(f"[{task}] SKIP (missing data at {obliq_root})")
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
    doc_embs = encode_batch(
        model, tokenizer, doc_texts, prefix=args.passage_prefix,
        batch_size=args.doc_batch_size, max_length=args.max_doc_tokens,
        device=args.device, dtype=args.dtype_t,
    )
    print(f"[{task}] doc encode took {time.time()-t0:.1f}s, shape={doc_embs.shape}")

    t1 = time.time()
    q_texts = [q for _, q in queries]
    q_embs = encode_batch(
        model, tokenizer, q_texts, prefix=args.query_prefix,
        batch_size=args.query_batch_size, max_length=args.max_query_tokens,
        device=args.device, dtype=args.dtype_t,
    )
    print(f"[{task}] query encode took {time.time()-t1:.1f}s, shape={q_embs.shape}")

    # Scoring: Q @ D.T (both already L2-normed). Top-k per row.
    t2 = time.time()
    scores = q_embs @ doc_embs.T  # (Q, N)
    k = args.top_k
    # Top-k partial sort for speed
    topk_idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    # Sort each row's top-k by exact score desc
    row_idx = np.arange(scores.shape[0])[:, None]
    topk_scores = scores[row_idx, topk_idx]
    order = np.argsort(-topk_scores, axis=1)
    topk_idx = topk_idx[row_idx, order]
    print(f"[{task}] scoring + top-{k} took {time.time()-t2:.1f}s")

    # Build ranked_ids per query, apply excluded mask, compute metrics
    qids = [qid for qid, _ in queries]
    accum = {f"{m}@{k}_gold": [] for m in ("ndcg", "recall") for k in (10, 50)}
    accum.update({f"recall@{k}_gold": [] for k in (10, 50, 100)})
    accum.update({f"{m}@{k}_pool": [] for m in ("ndcg", "recall") for k in (10, 50)})
    accum.update({f"recall@{k}_pool": [] for k in (10, 50, 100)})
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
    ap.add_argument("--model_path", required=True)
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
    ap.add_argument("--trust_remote_code", action="store_true", default=True)
    args = ap.parse_args()

    args.dtype_t = {"bf16": torch.bfloat16, "fp16": torch.float16,
                    "fp32": torch.float32}[args.dtype]

    print(f"[load] {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,
                                              trust_remote_code=args.trust_remote_code)
    model = AutoModel.from_pretrained(args.model_path,
                                      trust_remote_code=args.trust_remote_code,
                                      dtype=args.dtype_t)
    model = model.to(args.device).eval()
    print(f"[load] hidden_size={model.config.hidden_size} params="
          f"{sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    os.makedirs(args.out_dir, exist_ok=True)
    all_results = {}
    for task in args.tasks:
        try:
            all_results[task] = evaluate_task(task, model, tokenizer, args)
        except Exception as e:
            print(f"[{task}] FAILED: {e}")
            all_results[task] = {"error": str(e)}

    out = Path(args.out_dir) / f"results_{args.run_tag}.json"
    out.write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote → {out}")


if __name__ == "__main__":
    main()
