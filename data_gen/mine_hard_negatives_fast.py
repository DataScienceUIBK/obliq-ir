"""Fast hard-negative mining using `bm25s` (Numba+SciPy under the hood).

Drop-in replacement for `mine_hard_negatives.py` — same input/output schema,
~50-100x faster on large corpora (213k congress, 507k wildchat).

bm25s docs: https://github.com/xhluca/bm25s
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import bm25s
import numpy as np
from tqdm import tqdm

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from io_utils import load_corpus, iter_jsonl, write_jsonl  # noqa: E402


_TOK = re.compile(r"\w+")


def tokenize_one(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=["twitter", "wildchat", "math", "writing", "congress"])
    ap.add_argument("--num_neg", type=int, default=4)
    ap.add_argument("--hard_neg_start", type=int, default=20)
    ap.add_argument("--top_k", type=int, default=200)
    ap.add_argument("--max_doc_chars", type=int, default=16000)
    args = ap.parse_args()

    obliq_root = ROOT / "outputs" / "obliq_local" / args.task
    corpus_path = obliq_root / "corpus.jsonl"
    forbidden_path = obliq_root / "forbidden_pos_ids.json"
    queries_path = ROOT / "outputs" / "queries" / f"{args.task}.jsonl"
    cluster_path = ROOT / "outputs" / "clusters" / f"{args.task}.json"
    out_path = ROOT / "outputs" / "queries" / f"{args.task}.with_negs.jsonl"

    doc_ids, texts = load_corpus(corpus_path)
    id2text = dict(zip(doc_ids, texts))
    doc_idx = {d: i for i, d in enumerate(doc_ids)}
    forbidden = set(json.loads(forbidden_path.read_text())) \
        if forbidden_path.exists() else set()
    clusters: dict[str, str] = json.loads(cluster_path.read_text()) \
        if cluster_path.exists() else {}
    print(f"[{args.task}] corpus={len(doc_ids)}  "
          f"clusters_loaded={len(clusters)}  forbidden={len(forbidden)}")

    print(f"[{args.task}] tokenizing corpus with bm25s ...")
    capped = [t[:args.max_doc_chars] for t in texts]
    corpus_tokens = bm25s.tokenize(capped, stopwords=None, show_progress=True)
    print(f"[{args.task}] indexing BM25 ...")
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)
    print(f"[{args.task}] BM25 ready")

    rows_in = list(iter_jsonl(queries_path))
    print(f"[{args.task}] mining negatives for {len(rows_in)} queries (top_k={args.top_k})")

    # Batch-tokenize queries once (this also caches stopwords from corpus)
    q_strs = [row["query"] for row in rows_in]
    q_tokens = bm25s.tokenize(q_strs, stopwords=None, show_progress=True)

    # Single-call retrieval; bm25s handles batching internally and uses numba
    print(f"[{args.task}] batch retrieval (all queries) ...")
    results, _ = retriever.retrieve(q_tokens, k=args.top_k, show_progress=True)
    all_indices = np.asarray(results, dtype=np.int64)

    print(f"[{args.task}] filtering negatives ...")
    rows_out = []
    for qi, row in enumerate(tqdm(rows_in)):
        pos_id = row["doc_id"]
        pos_cluster = clusters.get(pos_id, "")
        negs: list[str] = []
        for rank, idx in enumerate(all_indices[qi]):
            if rank < args.hard_neg_start:
                continue
            cand_id = doc_ids[idx]
            if cand_id == pos_id:
                continue
            if cand_id in forbidden:
                continue
            cand_cluster = clusters.get(cand_id, "")
            if pos_cluster and cand_cluster and cand_cluster == pos_cluster \
                    and cand_cluster != "SENTINEL":
                continue
            negs.append(texts[idx])
            if len(negs) >= args.num_neg:
                break
        if not negs:
            continue
        out = dict(row)
        out["pos_text"] = id2text.get(pos_id, "")
        out["neg"] = negs
        if not out["pos_text"]:
            continue
        rows_out.append(out)

    write_jsonl(rows_out, out_path)
    print(f"[{args.task}] wrote {len(rows_out)} rows → {out_path}")


if __name__ == "__main__":
    main()
