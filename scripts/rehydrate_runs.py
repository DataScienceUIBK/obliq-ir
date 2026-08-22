#!/usr/bin/env python3
"""Reattach document text to a slim OBLIQ-IR run file.

Run files on the Hub store only [doc_id, score] pairs. This restores the full
{"qid", "query", "topk":[{"doc_id","score","text"}]} format that the rerankers consume.

    python scripts/rehydrate_runs.py --run runs/obliq_ir_dense/writing.jsonl \
        --task writing --obliq_root outputs/obliq_local --out writing_full.jsonl
"""
import argparse, json
from pathlib import Path


def load_jsonl_map(path, key_fields, text_fields):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            k = next((str(r[k]) for k in key_fields if k in r and r[k] is not None), None)
            t = next((r[k] for k in text_fields if k in r and r[k]), None)
            if k is not None and t is not None:
                out[k] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="slim run file")
    ap.add_argument("--task", required=True)
    ap.add_argument("--obliq_root", default="outputs/obliq_local",
                    help="directory holding <task>/corpus.jsonl and <task>/queries.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.obliq_root) / args.task
    docs = load_jsonl_map(root / "corpus.jsonl", ["_id", "id"], ["text", "contents"])
    qs = load_jsonl_map(root / "queries.jsonl", ["_id", "id", "query_id"], ["text", "query", "question"])
    print(f"[{args.task}] corpus={len(docs)} queries={len(qs)}")

    n = missing = 0
    with open(args.run) as f, open(args.out, "w") as o:
        for line in f:
            r = json.loads(line)
            qid = str(r["qid"])
            topk = []
            for doc_id, score in r["topk"]:
                text = docs.get(str(doc_id))
                if text is None:
                    missing += 1
                    continue
                topk.append({"doc_id": str(doc_id), "score": float(score), "text": text})
            o.write(json.dumps({"qid": qid, "query": qs.get(qid, ""), "topk": topk}) + "\n")
            n += 1
    print(f"[{args.task}] wrote {n} rows -> {args.out}" + (f"  ({missing} doc ids unresolved)" if missing else "  (all doc ids resolved)"))


if __name__ == "__main__":
    main()
