"""Per-query NDCG@10 + paired bootstrap CIs for our main results table.

For each task, compares two policies (e.g. dense vs TR) by computing per-qid
NDCG@10 on both rankings, then paired bootstrap CI over the difference.
"""
from __future__ import annotations

import argparse
import json
import math
import random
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


def per_qid_ndcg(ranking_path: Path, task: str, k: int = 10, mode: str = "gold"):
    obliq_root = ROOT / "outputs" / "obliq_local" / task
    qrels_gold = load_qrels(obliq_root / "qrels.tsv")
    qrels_pool = load_qrels(obliq_root / "qrels_pool.tsv")
    qrels_combined = {qid: dict(qrels_gold.get(qid, {})) for qid in qrels_gold}
    for qid, ds in qrels_pool.items():
        qrels_combined.setdefault(qid, {}).update(ds)
    excluded = load_excluded(obliq_root / "per_query_excluded_ids.json")
    qrels = qrels_combined if mode == "pool" else qrels_gold

    out = {}
    with ranking_path.open() as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["qid"])
            excluded_ids = excluded.get(qid, set())
            ranked = [d for d in _doc_ids(row["topk"]) if d not in excluded_ids]
            g = qrels.get(qid, {}) or qrels_gold.get(qid, {})
            out[qid] = ndcg_at_k(ranked, g, k)
    return out


def bootstrap_paired(diffs, n_resamples=10000, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs)
    n = len(arr)
    means = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means.append(arr[idx].mean())
    means = np.array(means)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two_sided = 2 * min((means >= 0).mean(), (means <= 0).mean())
    return {
        "diff_mean": float(arr.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": float(p_two_sided),
        "n_queries": int(n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranking_a", required=True, help="path to baseline ranking JSONL")
    ap.add_argument("--ranking_b", required=True, help="path to challenger ranking JSONL")
    ap.add_argument("--task", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--mode", default="gold", choices=["gold", "pool"])
    ap.add_argument("--n_resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    a = per_qid_ndcg(Path(args.ranking_a), args.task, args.k, args.mode)
    b = per_qid_ndcg(Path(args.ranking_b), args.task, args.k, args.mode)
    common = sorted(set(a) & set(b))
    diffs = [b[q] - a[q] for q in common]
    res = bootstrap_paired(diffs, args.n_resamples, args.seed)
    res["ndcg_a"] = float(np.mean([a[q] for q in common]))
    res["ndcg_b"] = float(np.mean([b[q] for q in common]))
    res["task"] = args.task
    res["k"] = args.k
    res["mode"] = args.mode
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
