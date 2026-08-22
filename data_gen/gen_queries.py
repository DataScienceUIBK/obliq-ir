"""Stage C: ReasonIR-style doc2query (HQ) + CoT reasoning.

For each (document, attribute_summary), Qwen3.6-27B produces:
  1. a JSON object with key "hard_query" → a list of vocabulary-disjoint
     queries (mirrors ReasonIR DOC2HARD_QUERY).
  2. a CoT reasoning trace for each query (mirrors ReasonIR PROMPT_COT_BRIGHT,
     but adapted to OBLIQ — see prompts.PROMPT_COT_OBLIQ).

Outputs ``outputs/queries/{task}.jsonl`` rows:
    {"doc_id": ..., "attribute": ..., "query": ..., "reasoning": ...}

We will mine hard negatives separately, then assemble the final train.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from io_utils import iter_jsonl, append_jsonl, load_corpus  # noqa: E402
from prompts import (  # noqa: E402
    QUERY_SYSTEM_BY_TASK, query_user_prompt,
    PROMPT_COT_OBLIQ, cot_user_prompt,
)
from vllm_client import VLLMClient, extract_json  # noqa: E402
from cluster_attributes import SENTINELS  # noqa: E402


def truncate(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def already_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {row["doc_id"] for row in iter_jsonl(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(QUERY_SYSTEM_BY_TASK))
    ap.add_argument("--queries_per_doc", type=int, default=1)
    ap.add_argument("--num_docs", type=int, default=-1,
                    help="cap on docs to query-gen (after attribute filter)")
    ap.add_argument("--max_doc_chars", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--shuffle_seed", type=int, default=0)
    ap.add_argument("--skip_cot", action="store_true",
                    help="Skip CoT reasoning generation (v4 LoRA training doesn't use it; 2x faster)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    obliq_root = ROOT / "outputs" / "obliq_local" / args.task
    corpus_path = obliq_root / "corpus.jsonl"
    forbidden_path = obliq_root / "forbidden_pos_ids.json"
    ann_path = ROOT / "outputs" / "annotations" / f"{args.task}.jsonl"
    out_path = ROOT / "outputs" / "queries" / f"{args.task}.jsonl"
    cache_dir = ROOT / "cache" / "vllm" / f"queries_{args.task}"

    # ------------------------------------------------------------------
    # Load corpus, annotations, and forbidden (eval-gold) ids
    # ------------------------------------------------------------------
    doc_ids, texts = load_corpus(corpus_path)
    id2text = dict(zip(doc_ids, texts))
    annotations = {row["doc_id"]: row["attribute"] for row in iter_jsonl(ann_path)}
    forbidden = set(json.loads(forbidden_path.read_text())) if forbidden_path.exists() else set()
    print(f"[{args.task}] corpus={len(id2text)} annotated={len(annotations)} "
          f"forbidden_pos={len(forbidden)}")

    # ------------------------------------------------------------------
    # Select usable (doc_id, text, attribute) triples
    # ------------------------------------------------------------------
    usable: list[tuple[str, str, str]] = []
    for did, attr in annotations.items():
        a = (attr or "").strip()
        if not a or a in SENTINELS:
            continue
        if did in forbidden:
            # Don't generate positives for docs that appear as gold in eval.
            continue
        text = id2text.get(did)
        if not text:
            continue
        usable.append((did, text, a))

    if args.shuffle_seed >= 0:
        random.Random(args.shuffle_seed).shuffle(usable)
    if args.num_shards > 1:
        # Deterministic sharding by doc_id hash so multiple parallel workers
        # cover disjoint subsets and don't duplicate work.
        import hashlib
        def in_shard(did):
            h = int(hashlib.sha256(did.encode()).hexdigest(), 16)
            return (h % args.num_shards) == args.shard
        usable = [u for u in usable if in_shard(u[0])]
        print(f"[{args.task}] shard {args.shard}/{args.num_shards}: {len(usable)} docs")
    if args.num_docs > 0:
        usable = usable[:args.num_docs]
    done = already_done(out_path)
    usable = [u for u in usable if u[0] not in done]
    print(f"[{args.task}] usable docs after filter: {len(usable)}  "
          f"(skip {len(done)} already done)")
    if not usable:
        return

    cli = VLLMClient(cache_dir=str(cache_dir),
                     temperature=args.temperature,
                     max_tokens=args.max_tokens,
                     concurrency=args.concurrency)

    sys_q = QUERY_SYSTEM_BY_TASK[args.task].format(num_questions=args.queries_per_doc)
    sys_cot = PROMPT_COT_OBLIQ

    BATCH = 48
    for start in range(0, len(usable), BATCH):
        chunk = usable[start:start + BATCH]
        # ---- Stage C1: generate hard_query JSON ----
        q_prompts = [
            (sys_q,
             query_user_prompt(truncate(t, args.max_doc_chars), a))
            for _, t, a in chunk
        ]
        q_outs = cli.generate_batch(q_prompts, progress=False)

        queries_by_doc: list[list[str]] = []
        for raw in q_outs:
            j = extract_json(raw)
            qs = []
            if j and isinstance(j.get("hard_query"), list):
                for q in j["hard_query"]:
                    if isinstance(q, str) and q.strip():
                        qs.append(q.strip())
                    elif isinstance(q, dict):
                        scen = (q.get("scenario") or "").strip()
                        ques = (q.get("question") or q.get("query") or "").strip()
                        merged = (scen + " " + ques).strip()
                        if merged:
                            qs.append(merged)
            queries_by_doc.append(qs[:args.queries_per_doc])

        # ---- Stage C2: generate CoT reasoning per (doc, query) ----
        cot_by_pair: dict[tuple[int, int], str] = {}
        if not args.skip_cot:
            flat: list[tuple[int, int, str]] = []  # (doc_idx, q_idx, query)
            for di, qs in enumerate(queries_by_doc):
                for qi, q in enumerate(qs):
                    flat.append((di, qi, q))
            cot_prompts = [(sys_cot, cot_user_prompt(q)) for _, _, q in flat]
            cot_outs = cli.generate_batch(cot_prompts, progress=False) if flat else []
            for (di, qi, _q), reasoning in zip(flat, cot_outs):
                cot_by_pair[(di, qi)] = (reasoning or "").strip()

        rows = []
        for di, (did, _t, attr) in enumerate(chunk):
            for qi, q in enumerate(queries_by_doc[di]):
                rows.append({
                    "doc_id": did,
                    "attribute": attr,
                    "query": q,
                    "reasoning": cot_by_pair.get((di, qi), ""),
                })
        append_jsonl(rows, out_path)
        print(f"[{args.task}] {start + len(chunk)}/{len(usable)}  "
              f"(rows written this chunk: {len(rows)})")

    print(f"[{args.task}] done → {out_path}")


if __name__ == "__main__":
    main()
