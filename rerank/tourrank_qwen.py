"""TourRank with Qwen3.6-27B via vLLM.

Port of TourRank_multiprocessing.py adapted to:
- vLLM OpenAI-compatible API (Qwen3.6-27B) instead of OpenAI GPT
- Our v6 topk JSONL format (rerank/save_topk.py output)
- ThreadPoolExecutor concurrency instead of multiprocessing

Tournament stages applied to top-K=100 dense candidates per query:
  100 -> top-50  (5 groups of 20 -> select top-10 each)
  50  -> top-20  (5 groups of 10 -> select top-4 each)
  20  -> top-10  (1 group of 20 -> select top-10)
  10  -> top-5   (1 group of 10 -> select top-5)
  5   -> top-2   (1 group of 5 -> select top-2)

Each tournament Y is independent (different random group shuffles); final score
is sum over Y tournaments. Y=5 by default (paper uses Y=10).

Input  : <in_dir>/<task>_topk.jsonl
Output : <out_dir>/<task>_tourrank.jsonl  (same shape, topk reordered)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_gen"))

from vllm_client import VLLMClient  # noqa: E402


SYSTEM_PROMPT = (
    "You are an intelligent assistant that can compare multiple documents "
    "based on their relevancy to the given query."
)


def make_prompt(query: str, passages: list[str], M: int) -> str:
    N = len(passages)
    body = "\n".join(f"Document {i+1}: {p}" for i, p in enumerate(passages))
    return (
        f"I will provide you with the given query and {N} documents.\n"
        f"Consider the content of all the documents comprehensively and "
        f"select the {M} documents that are most relevant to the given "
        f"query: {query}.\n\n"
        f"{body}\n\n"
        f"The Query is: {query}.\n"
        f"Now, you must output the top {M} documents that are most relevant "
        f"to the Query using the following format strictly, and nothing else. "
        f"Don't output any explanation, just the following format:\n"
        f"Document A, Document B, ..."
    )


_DOC_RE = re.compile(r"Document\s+(\d+)", re.IGNORECASE)


def parse_top_M(answer: str, group_doc_ids: list[int], M: int) -> list[int]:
    """Return at most M doc_ids that the LLM picked from this group."""
    if not answer:
        return []
    # Try last line first (the format ask) then full text
    lines = [l for l in answer.strip().split("\n") if "Document" in l]
    target = lines[-1] if lines else answer
    out: list[int] = []
    seen = set()
    for m in _DOC_RE.findall(target):
        try:
            idx = int(m) - 1
        except ValueError:
            continue
        if 0 <= idx < len(group_doc_ids) and idx not in seen:
            out.append(group_doc_ids[idx])
            seen.add(idx)
        if len(out) >= M:
            break
    return out


def groups_skip(doc_ids: list[int], n_groups: int, per_group: int) -> list[list[int]]:
    """Round-robin partition (as in TourRank): doc i goes to group (i % n_groups)."""
    groups: list[list[int]] = [[] for _ in range(n_groups)]
    total = n_groups * per_group
    for i in range(min(total, len(doc_ids))):
        groups[i % n_groups].append(doc_ids[i])
    return groups


def llm_pick(client: VLLMClient, query: str, group_doc_ids: list[int],
             texts: dict[int, str], M: int, max_chars: int) -> list[int]:
    """Ask the LLM to pick top-M from this group; returns global doc indices."""
    shuffled = list(group_doc_ids)
    random.shuffle(shuffled)
    passages = []
    for d in shuffled:
        t = texts[d]
        if len(t) > max_chars:
            t = t[:max_chars].rsplit(" ", 1)[0] + " ..."
        passages.append(t)
    prompt = make_prompt(query, passages, M)
    ans = client.generate(prompt, system_prompt=SYSTEM_PROMPT)
    return parse_top_M(ans, shuffled, M)


def tournament_once(client: VLLMClient, query: str, doc_ids: list[int],
                    texts: dict[int, str], max_chars: int) -> dict[int, int]:
    """Run one full tournament: 5 elimination stages.
    Returns a dict doc_id -> wins (0..5).
    """
    score: dict[int, int] = {d: 0 for d in doc_ids}

    # Stage 1: 100 -> 50 (5 groups of 20, pick top-10 each)
    stage_ids = list(doc_ids)
    groups = groups_skip(stage_ids, n_groups=5, per_group=20)
    for g in groups:
        if not g:
            continue
        picked = llm_pick(client, query, g, texts, M=10, max_chars=max_chars)
        for d in picked:
            score[d] += 1
    ranked = sorted(score.keys(), key=lambda d: score[d], reverse=True)

    # Stage 2: 50 -> 20 (5 groups of 10, pick top-4 each)
    stage_ids = ranked[:50]
    groups = groups_skip(stage_ids, n_groups=5, per_group=10)
    for g in groups:
        if not g:
            continue
        picked = llm_pick(client, query, g, texts, M=4, max_chars=max_chars)
        for d in picked:
            score[d] += 1
    ranked = sorted(score.keys(), key=lambda d: score[d], reverse=True)

    # Stage 3: 20 -> 10 (1 group of 20)
    stage_ids = ranked[:20]
    picked = llm_pick(client, query, stage_ids, texts, M=10, max_chars=max_chars)
    for d in picked:
        score[d] += 1
    ranked = sorted(score.keys(), key=lambda d: score[d], reverse=True)

    # Stage 4: 10 -> 5 (1 group of 10)
    stage_ids = ranked[:10]
    picked = llm_pick(client, query, stage_ids, texts, M=5, max_chars=max_chars)
    for d in picked:
        score[d] += 1
    ranked = sorted(score.keys(), key=lambda d: score[d], reverse=True)

    # Stage 5: 5 -> 2 (1 group of 5)
    stage_ids = ranked[:5]
    picked = llm_pick(client, query, stage_ids, texts, M=2, max_chars=max_chars)
    for d in picked:
        score[d] += 1
    return score


def tournament_rerank(client: VLLMClient, query: str, candidates: list[dict],
                      Y: int = 5, max_chars: int = 2000) -> list[dict]:
    """Run Y tournaments and aggregate wins."""
    doc_ids = list(range(len(candidates)))
    texts = {i: candidates[i].get("text", "") for i in doc_ids}
    agg: dict[int, int] = defaultdict(int)
    for _ in range(Y):
        sc = tournament_once(client, query, doc_ids, texts, max_chars)
        for d, w in sc.items():
            agg[d] += w
    # Sort by aggregated wins (desc); break ties by original order
    order = sorted(doc_ids, key=lambda d: (-agg[d], d))
    out = []
    for j, idx in enumerate(order):
        c = dict(candidates[idx])
        c["tourrank_score"] = agg[idx]
        c["tourrank_rank"] = j + 1
        out.append(c)
    return out


def process_query(client: VLLMClient, row: dict, rerank_top_k: int,
                  Y: int, max_chars: int) -> dict:
    top = row["topk"][:rerank_top_k]
    if len(top) <= 5:
        return row
    reordered = tournament_rerank(client, row["query"], top, Y=Y,
                                   max_chars=max_chars)
    tail = row["topk"][rerank_top_k:]
    return {**row, "topk": reordered + tail, "tourrank_Y": Y,
            "tourrank_top_k": rerank_top_k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tasks", nargs="*", required=True)
    ap.add_argument("--rerank_top_k", type=int, default=100)
    ap.add_argument("--Y", type=int, default=5,
                    help="number of independent tournaments to aggregate")
    ap.add_argument("--max_passage_chars", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--vllm_base_url", default=None)
    ap.add_argument("--cache_dir", default=str(ROOT / "outputs" / "cache" / "tourrank_vllm"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(0)

    client = VLLMClient(
        base_url=args.vllm_base_url or os.environ.get("VLLM_BASE_URL",
                                                      "http://127.0.0.1:8000/v1"),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        cache_dir=args.cache_dir,
        concurrency=args.concurrency,
        enable_thinking=False,
    )

    for task in args.tasks:
        in_path = Path(args.in_dir) / f"{task}_topk.jsonl"
        if not in_path.exists():
            print(f"[{task}] SKIP (no {in_path})")
            continue
        out_path = Path(args.out_dir) / f"{task}_tourrank.jsonl"
        rows = [json.loads(l) for l in in_path.open()]
        if args.limit:
            rows = rows[:args.limit]
        # Each tournament does ~13 LLM calls (5+5+1+1+1). Y tournaments * Q queries.
        approx_calls = 13 * args.Y * len(rows)
        print(f"\n=== [{task}] TourRank {len(rows)} queries, Y={args.Y} "
              f"(~{approx_calls} LLM calls @ concurrency={args.concurrency}) ===")
        out_lines: list[str | None] = [None] * len(rows)
        t0 = time.time()

        def _do(qi: int, row: dict):
            r = process_query(client, row, args.rerank_top_k, args.Y,
                              args.max_passage_chars)
            return qi, json.dumps(r)

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_do, qi, r) for qi, r in enumerate(rows)]
            done = 0
            for fut in as_completed(futs):
                try:
                    qi, s = fut.result()
                    out_lines[qi] = s
                except Exception as e:
                    print(f"[{task}] q failed: {e}")
                done += 1
                if done % 10 == 0:
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed else 0
                    eta = (len(rows) - done) / rate if rate else 0
                    print(f"[{task}] {done}/{len(rows)} in {elapsed:.0f}s "
                          f"(rate={rate:.2f}q/s, eta={eta:.0f}s)")

        with out_path.open("w") as f:
            for line in out_lines:
                if line:
                    f.write(line + "\n")
        print(f"[{task}] wrote {sum(1 for x in out_lines if x)} → {out_path} "
              f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
