"""Task-conditional listwise reranker using Qwen3.6-27B via vLLM.

Unlike TourRank (which uses generic "relevance"), this reranker uses task-specific
criteria for each OBLIQ axis:
  - math: analogous problem-solving technique
  - twitter: same opinion/sentiment (not topic)
  - writing: same authorial style (ignore topic)
  - congress: matches imprecise/tip-of-tongue description
  - wildchat: same AI-assistant FAILURE mode (not topic)

The model is shown top-K candidate documents in one prompt and asked to
return the ranked order with the task-specific criterion.

Output: same JSONL shape as save_topk.py — topk is reordered by the listwise rank.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_gen"))

from vllm_client import VLLMClient  # noqa: E402


TASK_INSTRUCTIONS = {
    "math": (
        "You are ranking math documents for ANALOGOUS PROBLEM-SOLVING TECHNIQUE. "
        "The query describes a math problem and its solution approach. "
        "Pick documents that use the SAME mathematical reasoning method, the same "
        "transformation, the same key insight, NOT documents about the same topic. "
        "A document about the same numerical topic but a different solution technique "
        "is LESS relevant than a document on a different topic that uses the same technique."
    ),
    "twitter": (
        "You are ranking tweets for SAME OPINION/SENTIMENT/COMPLAINT. "
        "The query expresses a viewpoint about a brand, product, or topic. "
        "Pick tweets that express the SAME opinion or complaint axis, even if about "
        "different brands or products. Topical overlap WITHOUT opinion alignment is "
        "irrelevant. Sarcasm and irony should be matched on actual sentiment, not surface text."
    ),
    "writing": (
        "You are ranking literary documents for SAME AUTHOR / SAME WRITING STYLE. "
        "The query is a passage. Pick documents that share the SAME AUTHORIAL STYLE "
        "(vocabulary register, sentence rhythm, punctuation habits, characteristic word choice) "
        "as the query, EVEN IF on a completely different topic. "
        "IGNORE topical similarity — only style/voice matters. "
        "A document on the same topic by a different author is NOT relevant. "
        "A document on a different topic by the same author IS relevant."
    ),
    "congress": (
        "You are ranking Congressional speeches for TIP-OF-TONGUE RETRIEVAL. "
        "The query is a partial, imprecise, or fragmented description of a speech. "
        "Pick speeches that match the LATENT DESCRIPTION even if the surface wording differs. "
        "The user remembers some features (themes, time period, speaker traits) but not "
        "exact phrases. Score by how well the speech satisfies the imprecise description."
    ),
    "wildchat": (
        "You are ranking AI-assistant conversations for SAME FAILURE MODE. "
        "The query describes a way an AI assistant failed (hallucinated, refused, became "
        "confused, gave inconsistent answers, was misled, exhibited a specific kind of bug). "
        "Pick conversations where the AI ASSISTANT exhibits the SAME failure mode as the "
        "query describes — NOT conversations on the same topic. "
        "Topical similarity is IRRELEVANT — what matters is whether the assistant's "
        "behavior matches the failure pattern in the query."
    ),
}


SYSTEM_PROMPT_FMT = (
    "You are an expert document ranker. "
    "{instruction} "
    "You will receive a query and a list of candidate documents. "
    "You must rank the candidates from MOST to LEAST relevant under this criterion. "
    "Return ONLY the ranking as a comma-separated list of document IDs, no explanation. "
    "Example output: 3, 7, 1, 5, 2, 8, 4, 6"
)


def make_prompt(task: str, query: str, passages: list[str]) -> tuple[str, str]:
    sys_p = SYSTEM_PROMPT_FMT.format(instruction=TASK_INSTRUCTIONS[task])
    body = "\n\n".join(f"[Document {i+1}]\n{p}" for i, p in enumerate(passages))
    user_p = (
        f"Query:\n{query}\n\n"
        f"Candidate documents ({len(passages)} total):\n{body}\n\n"
        f"Return the ranking from MOST to LEAST relevant as comma-separated IDs (1-{len(passages)})."
    )
    return sys_p, user_p


def parse_ranking(response: str, n: int) -> list[int]:
    """Parse '3, 7, 1, ...' → [3, 7, 1, ...] (1-indexed)."""
    # Find all integers in the response
    nums = re.findall(r"\b\d+\b", response)
    seen = set()
    out = []
    for s in nums:
        i = int(s)
        if 1 <= i <= n and i not in seen:
            seen.add(i)
            out.append(i)
    # Append any missing IDs at the end (preserve original order for them)
    for i in range(1, n + 1):
        if i not in seen:
            out.append(i)
    return out


def listwise_rerank_once(client: VLLMClient, task: str, query: str,
                         passages: list[str], max_pchars: int) -> list[int]:
    passages_trim = [p[:max_pchars] for p in passages]
    sys_p, user_p = make_prompt(task, query, passages_trim)
    response = client.generate(user_prompt=user_p, system_prompt=sys_p)
    return parse_ranking(response, len(passages))


def rerank_query(client: VLLMClient, row: dict, task: str,
                 rerank_top_k: int, max_pchars: int,
                 num_passes: int = 1) -> dict:
    topk = row["topk"][:rerank_top_k]
    passages = [d["text"] for d in topk]
    if len(passages) < 2:
        return row

    # Aggregate over multiple passes with different shuffles
    aggregated_score = [0.0] * len(passages)
    for pass_i in range(num_passes):
        perm = list(range(len(passages)))
        if pass_i > 0:
            random.shuffle(perm)
        shuffled = [passages[p] for p in perm]
        try:
            ranking = listwise_rerank_once(client, task, row["query"], shuffled, max_pchars)
        except Exception as e:
            ranking = list(range(1, len(passages) + 1))
        # ranking is 1-indexed positions in shuffled order; map back to original
        for rank_position, shuffled_id in enumerate(ranking):
            original_idx = perm[shuffled_id - 1]
            # Higher score = better rank → use (N - rank_position)
            aggregated_score[original_idx] += len(passages) - rank_position

    order = sorted(range(len(passages)), key=lambda i: -aggregated_score[i])
    reranked = [topk[i] for i in order]
    # Re-attach any docs beyond rerank_top_k unchanged
    out = dict(row)
    out["topk"] = reranked + row["topk"][rerank_top_k:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tasks", nargs="*", required=True)
    ap.add_argument("--rerank_top_k", type=int, default=20)
    ap.add_argument("--num_passes", type=int, default=1,
                    help="Number of independent shuffled passes per query (default 1)")
    ap.add_argument("--max_passage_chars", type=int, default=1200)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--vllm_base_url", default=None)
    ap.add_argument("--cache_dir", default=str(ROOT / "outputs" / "cache" / "listwise_vllm"))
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
        if task not in TASK_INSTRUCTIONS:
            print(f"[{task}] no task instruction defined; skipping")
            continue
        in_path = Path(args.in_dir) / f"{task}_topk.jsonl"
        if not in_path.exists():
            print(f"[{task}] SKIP (no {in_path})")
            continue
        out_path = Path(args.out_dir) / f"{task}_listwise.jsonl"
        rows = [json.loads(l) for l in in_path.open()]
        if args.limit:
            rows = rows[:args.limit]
        print(f"\n=== [{task}] LISTWISE-TASK-AWARE {len(rows)} queries, "
              f"top_k={args.rerank_top_k}, passes={args.num_passes} ===")
        out_lines: list[str | None] = [None] * len(rows)
        t0 = time.time()

        def _do(qi: int, row: dict):
            r = rerank_query(client, row, task, args.rerank_top_k,
                              args.max_passage_chars, args.num_passes)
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
                if done % 10 == 0 or done == len(rows):
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed else 0
                    eta = (len(rows) - done) / rate if rate else 0
                    print(f"[{task}] {done}/{len(rows)} in {elapsed:.0f}s "
                          f"(rate={rate:.2f}q/s, eta={eta:.0f}s)", flush=True)

        with out_path.open("w") as f:
            for line in out_lines:
                if line:
                    f.write(line + "\n")
        print(f"[{task}] wrote {sum(1 for x in out_lines if x)} → {out_path} "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
