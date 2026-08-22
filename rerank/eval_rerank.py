"""Compute NDCG@10/50 + Recall@10/50/100 from a topk JSONL file.

Works on both retrieve-only (save_topk.py) and reranked (rerank_qwen.py)
outputs since both have the same shape: each line has {qid, query,
topk: [{doc_id, ...}, ...]}.

Applies the same per-query excluded_ids mask as eval_obliq_st.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent


def _doc_ids(topk):
    """Accept both run formats: released slim [[doc_id, score], ...] and full
    [{"doc_id":..., "score":..., "text":...}, ...]."""
    out = []
    for d in topk:
        out.append(str(d[0]) if isinstance(d, (list, tuple)) else str(d["doc_id"]))
    return out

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


def evaluate_task(task: str, ranking_path: Path, obliq_root_base=None) -> dict:
    obliq_root = Path(obliq_root_base or (ROOT / "outputs" / "obliq_local")) / task
    qrels_gold = load_qrels(obliq_root / "qrels.tsv")
    qrels_pool = load_qrels(obliq_root / "qrels_pool.tsv")
    qrels_combined = {qid: dict(qrels_gold.get(qid, {})) for qid in qrels_gold}
    for qid, ds in qrels_pool.items():
        qrels_combined.setdefault(qid, {}).update(ds)
    excluded = load_excluded(obliq_root / "per_query_excluded_ids.json")

    accum = {k: [] for k in (
        "ndcg@10_gold", "ndcg@10_pool", "ndcg@50_gold", "ndcg@50_pool",
        "recall@10_gold", "recall@10_pool",
        "recall@50_gold", "recall@50_pool",
        "recall@100_gold", "recall@100_pool",
    )}

    n = 0
    with ranking_path.open() as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["qid"])
            excluded_ids = excluded.get(qid, set())
            ranked = [d for d in _doc_ids(row["topk"]) if d not in excluded_ids]
            g = qrels_gold.get(qid, {})
            p = qrels_combined.get(qid, {}) or g
            for kk in (10, 50):
                accum[f"ndcg@{kk}_gold"].append(ndcg_at_k(ranked, g, kk))
                accum[f"ndcg@{kk}_pool"].append(ndcg_at_k(ranked, p, kk))
            for kk in (10, 50, 100):
                accum[f"recall@{kk}_gold"].append(recall_at_k(ranked, g, kk))
                accum[f"recall@{kk}_pool"].append(recall_at_k(ranked, p, kk))
            n += 1

    out = {k: float(np.mean(v)) if v else 0.0 for k, v in accum.items()}
    out["n_queries"] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--tasks", nargs="*", required=True)
    ap.add_argument("--ranking_suffix", default="_topk.jsonl",
                    help="e.g. _topk.jsonl or _reranked.jsonl")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--obliq_root", default=str(ROOT / "outputs" / "obliq_local"),
                    help="directory holding <task>/qrels.tsv etc.")
    args = ap.parse_args()

    all_results = {}
    for task in args.tasks:
        p = Path(args.in_dir) / f"{task}{args.ranking_suffix}"
        if not p.exists():
            print(f"[{task}] SKIP (no {p})")
            continue
        print(f"[{task}] eval {p}")
        all_results[task] = evaluate_task(task, p, args.obliq_root)
        print(f"[{task}] {json.dumps(all_results[task], indent=2)}")

    Path(args.out_json).write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote → {args.out_json}")


if __name__ == "__main__":
    main()
