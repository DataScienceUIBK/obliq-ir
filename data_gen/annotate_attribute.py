"""Stage A: annotate every document with its latent attribute f(d).

Writes ``outputs/annotations/{task}.jsonl`` with rows
    {"doc_id": "...", "attribute": "<one-paragraph description>"}
Documents with no latent attribute (EXPLICIT_OR_NEWS / NO_FAILURE) are
written with attribute == that sentinel value so we can filter them later.

This mirrors OBLIQ-Bench's Stage 2 ("Annotation") in Figure 4, but here it is
used purely to seed training-data generation. We never look at the actual
qrels during this stage — it operates on the full corpus.

Run with the vLLM env, after starting the Qwen3.6-27B server.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

# Allow running as a script (no relative imports needed)
HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from io_utils import load_corpus, append_jsonl, iter_jsonl  # noqa: E402
from prompts import ATTRIBUTE_SYSTEM, attribute_user_prompt  # noqa: E402
from vllm_client import VLLMClient  # noqa: E402


def truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + " ..."


def already_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {row["doc_id"] for row in iter_jsonl(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(ATTRIBUTE_SYSTEM))
    ap.add_argument("--num_docs", type=int, default=-1,
                    help="cap on docs to annotate; -1 = all")
    ap.add_argument("--shuffle_seed", type=int, default=0)
    ap.add_argument("--max_doc_chars", type=int, default=20000,
                    help="hard cap on document characters fed to the LLM")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max_tokens", type=int, default=512)
    args = ap.parse_args()

    obliq_root = ROOT / "outputs" / "obliq_local" / args.task
    corpus_path = obliq_root / "corpus.jsonl"
    out_path = ROOT / "outputs" / "annotations" / f"{args.task}.jsonl"
    cache_dir = ROOT / "cache" / "vllm" / f"annotate_{args.task}"

    doc_ids, texts = load_corpus(corpus_path)
    print(f"[{args.task}] loaded {len(doc_ids)} corpus docs")

    pairs = list(zip(doc_ids, texts))
    if args.shuffle_seed >= 0:
        random.Random(args.shuffle_seed).shuffle(pairs)
    if args.num_docs > 0:
        pairs = pairs[:args.num_docs]
    done = already_done(out_path)
    pairs = [p for p in pairs if p[0] not in done]
    if not pairs:
        print(f"[{args.task}] nothing to do (already annotated {len(done)})")
        return
    print(f"[{args.task}] {len(pairs)} docs to annotate (skip {len(done)} done)")

    cli = VLLMClient(
        cache_dir=str(cache_dir),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
    )
    sys_prompt = ATTRIBUTE_SYSTEM[args.task]

    BATCH = 64  # write incrementally so re-runs resume
    for start in range(0, len(pairs), BATCH):
        chunk = pairs[start:start + BATCH]
        user_prompts = [
            (sys_prompt,
             attribute_user_prompt(args.task, truncate(t, args.max_doc_chars)))
            for _, t in chunk
        ]
        outputs = cli.generate_batch(user_prompts, progress=False)
        rows = [{"doc_id": did, "attribute": (out or "").strip()}
                for (did, _), out in zip(chunk, outputs)]
        append_jsonl(rows, out_path)
        print(f"[{args.task}] {start + len(chunk)}/{len(pairs)}")

    print(f"[{args.task}] done → {out_path}")


if __name__ == "__main__":
    main()
