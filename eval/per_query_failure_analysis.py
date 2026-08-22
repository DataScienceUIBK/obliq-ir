"""Per-query failure analysis on the v7-v3 full pipeline.

For each task, find queries where the policy:
  (a) wins by a wide margin (over dense baseline)
  (b) loses by a wide margin
  (c) is identical to dense (no rerank gain)
Save a JSON report with summary stats + the worst N queries.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # repo root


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
    if not Path(path).exists():
        return {}
    with open(path) as f:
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
    if not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text())
    return {str(k): set(map(str, v or [])) for k, v in raw.items()}


def per_qid_ndcg10(ranking_path, task, obliq_root_base):
    obliq_root = Path(obliq_root_base) / task
    qg = load_qrels(obliq_root / "qrels.tsv")
    excluded = load_excluded(obliq_root / "per_query_excluded_ids.json")
    out = {}
    text = {}
    with open(ranking_path) as f:
        for line in f:
            r = json.loads(line)
            qid = str(r["qid"])
            exc = excluded.get(qid, set())
            ranked = [d for d in _doc_ids(r["topk"]) if d not in exc]
            out[qid] = ndcg_at_k(ranked, qg.get(qid, {}), 10)
            text[qid] = (r.get("query") or "")[:300]
    return out, text


def main():
    ap = argparse.ArgumentParser(
        description="Per-query helped/hurt/tied breakdown for the chosen reranker policy.")
    ap.add_argument("--dense_dir", default=str(ROOT / "data" / "runs" / "obliq_ir_dense"),
                    help="directory of dense run files, one <task>.jsonl per task")
    ap.add_argument("--rerank_dir", default=str(ROOT / "data" / "runs" / "obliq_ir_tourrank"),
                    help="directory of reranked run files (Writing uses the dense run by policy)")
    ap.add_argument("--obliq_root", default=str(ROOT / "outputs" / "obliq_local"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "analysis" / "per_query_failure.json"))
    args = ap.parse_args()

    def pick(d, task):
        for name in (f"{task}.jsonl", f"{task}_topk.jsonl", f"{task}_tourrank.jsonl"):
            c = Path(d) / name
            if c.exists():
                return c
        return None

    summary = {}
    for task in ["twitter", "math", "writing", "congress"]:
        dense_path = pick(args.dense_dir, task)
        full_path = dense_path if task == "writing" else pick(args.rerank_dir, task)
        if dense_path is None or full_path is None:
            print(f"[{task}] SKIP (run file missing)")
            continue
        d_ndcg, q_text = per_qid_ndcg10(dense_path, task, args.obliq_root)
        f_ndcg, _ = per_qid_ndcg10(full_path, task, args.obliq_root)

        common = sorted(set(d_ndcg) & set(f_ndcg))
        deltas = [(q, f_ndcg[q] - d_ndcg[q], d_ndcg[q], f_ndcg[q]) for q in common]
        deltas.sort(key=lambda x: x[1])

        n = len(deltas)
        n_helped = sum(1 for _, dt, _, _ in deltas if dt > 0.001)
        n_hurt = sum(1 for _, dt, _, _ in deltas if dt < -0.001)
        n_tied = n - n_helped - n_hurt
        n_zero = sum(1 for _, _, dn, fn in deltas if dn == 0 and fn == 0)

        summary[task] = {
            "n_queries": n,
            "n_helped": n_helped,
            "n_hurt": n_hurt,
            "n_tied": n_tied,
            "n_zero_both": n_zero,
            "frac_zero_both": round(n_zero / n, 3) if n else 0,
            "worst_3_for_us": [
                {"qid": q, "delta": round(dt, 3), "dense": round(dn, 3), "full": round(fn, 3),
                 "query": q_text.get(q, "")}
                for q, dt, dn, fn in deltas[:3]
            ],
            "best_3_for_us": [
                {"qid": q, "delta": round(dt, 3), "dense": round(dn, 3), "full": round(fn, 3),
                 "query": q_text.get(q, "")}
                for q, dt, dn, fn in deltas[-3:][::-1]
            ],
        }
        print(f"[{task}] n={n}  helped={n_helped} hurt={n_hurt} tied={n_tied} (zero_both={n_zero})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
