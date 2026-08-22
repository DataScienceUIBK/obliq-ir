"""Materialize OBLIQ-Bench corpora + qrels locally and build the forbidden
positive set (= every doc id in qrels.tsv ∪ qrels_pool.tsv across all tasks).

The HF cache already contains the dataset; this script normalizes layout to:
    outputs/obliq_local/{task}/corpus.jsonl
    outputs/obliq_local/{task}/queries.jsonl
    outputs/obliq_local/{task}/qrels.tsv          (gold)
    outputs/obliq_local/{task}/qrels_pool.tsv     (pooled, if present)
    outputs/obliq_local/{task}/forbidden_pos_ids.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

# Where the OBLIQ-Bench snapshot lives.
#   - set OBLIQ_BENCH_SNAPSHOT to a directory you already have, or
#   - leave it unset and the snapshot is fetched from the Hub on first run.
_local = os.environ.get("OBLIQ_BENCH_SNAPSHOT")
if _local:
    OBLIQ_SNAPSHOT = Path(_local)
else:
    from huggingface_hub import snapshot_download
    OBLIQ_SNAPSHOT = Path(snapshot_download("dianetc/OBLIQ-Bench", repo_type="dataset"))

# task_name -> relative path inside the snapshot
TASKS = {
    "twitter": "descriptive/twitter",
    "wildchat": "descriptive/wildchat",
    "math": "analogues/math",
    "writing": "analogues/writing",
    "congress": "tip-of-tongue/congress",
}

ROOT = Path(os.environ.get("OBLIQ_REPO_ROOT", Path(__file__).resolve().parent.parent))
DEFAULT_OUT = ROOT / "outputs" / "obliq_local"


def maybe_copy(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy(src, dst)
        return True
    return False


def load_qrels_doc_ids(path: Path) -> set[str]:
    """qrels.tsv has lines like: qid\t0\tdocid\tscore. Return the set of docids."""
    doc_ids: set[str] = set()
    if not path.exists():
        return doc_ids
    with path.open() as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                doc_ids.add(parts[2])
            elif len(parts) == 3:  # tolerate qid<TAB>docid<TAB>score
                doc_ids.add(parts[1])
    return doc_ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Materialise OBLIQ-Bench into a flat per-task layout.")
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT),
                    help=f"where to write <task>/{{corpus,queries}}.jsonl etc. (default: {DEFAULT_OUT})")
    args = ap.parse_args()
    global OUT
    OUT = Path(args.out_dir)
    print(f"[obliq] snapshot : {OBLIQ_SNAPSHOT}")
    print(f"[obliq] output   : {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, rel in TASKS.items():
        src_dir = OBLIQ_SNAPSHOT / rel
        dst_dir = OUT / task
        dst_dir.mkdir(parents=True, exist_ok=True)

        copied = []
        for fname in ("corpus/corpus.jsonl",
                      "queries+qrels/queries.jsonl",
                      "queries+qrels/qrels.tsv",
                      "queries+qrels/qrels_pool.tsv",
                      "queries+qrels/per_query_excluded_ids.json"):
            src = src_dir / fname
            dst = dst_dir / fname.split("/")[-1]
            if maybe_copy(src, dst):
                copied.append(fname)

        n_corpus = sum(1 for _ in (dst_dir / "corpus.jsonl").open()) \
            if (dst_dir / "corpus.jsonl").exists() else 0
        n_queries = sum(1 for _ in (dst_dir / "queries.jsonl").open()) \
            if (dst_dir / "queries.jsonl").exists() else 0
        forbidden = load_qrels_doc_ids(dst_dir / "qrels.tsv") \
            | load_qrels_doc_ids(dst_dir / "qrels_pool.tsv")
        (dst_dir / "forbidden_pos_ids.json").write_text(
            json.dumps(sorted(forbidden), indent=0))

        summary[task] = {
            "files": copied,
            "n_corpus": n_corpus,
            "n_queries": n_queries,
            "n_forbidden_pos": len(forbidden),
        }
        print(f"[{task}] corpus={n_corpus}  queries={n_queries}  "
              f"forbidden_pos={len(forbidden)}  files={copied}")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote summary to {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
