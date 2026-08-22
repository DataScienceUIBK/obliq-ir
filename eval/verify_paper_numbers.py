#!/usr/bin/env python3
"""Recompute every OBLIQ-IR result from the released run files and diff against the paper.

    python eval/verify_paper_numbers.py --runs data/runs --obliq_root outputs/obliq_local

Exits non-zero if any cell disagrees with the published value at 3-decimal rounding.
"""
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path


def dcg(rels, k):
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]) if r > 0)


def ndcg_at_k(ranked, qrels, k):
    ideal = dcg(sorted(qrels.values(), reverse=True)[:k], k)
    return dcg([qrels.get(d, 0) for d in ranked[:k]], k) / ideal if ideal > 0 else 0.0


def recall_at_k(ranked, qrels, k):
    gold = {d for d, r in qrels.items() if r > 0}
    return len(set(ranked[:k]) & gold) / len(gold) if gold else 0.0


def load_qrels(path):
    out = defaultdict(dict)
    if not path.exists():
        return {}
    for line in path.open():
        p = line.strip().split("\t")
        if len(p) < 3:
            continue
        qid, did, s = (p[0], p[2], p[3]) if len(p) == 4 else (p[0], p[1], p[2])
        try:
            out[str(qid)][str(did)] = int(float(s))
        except ValueError:
            pass
    return dict(out)


# published NDCG@10 Gold -- the numbers printed in the paper
PAPER = {
    "obliq_ir_dense":    {"writing": .211, "math": .140, "twitter": .151, "congress": .187},
    "obliq_ir_tourrank": {"math": .171, "twitter": .177, "congress": .281},
    "obliq_ir_listwise_k20": {"writing": .175, "math": .170, "twitter": .171, "congress": .207},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--obliq_root", default="outputs/obliq_local")
    args = ap.parse_args()

    bad = 0
    for run, tasks in PAPER.items():
        for task, published in tasks.items():
            f = Path(args.runs) / run / f"{task}.jsonl"
            if not f.exists():
                print(f"  SKIP {run}/{task} (missing {f})")
                continue
            root = Path(args.obliq_root) / task
            gold = load_qrels(root / "qrels.tsv")
            ex_path = root / "per_query_excluded_ids.json"
            excluded = ({str(k): set(map(str, v or []))
                         for k, v in json.loads(ex_path.read_text()).items()} if ex_path.exists() else {})
            vals = []
            for line in f.open():
                r = json.loads(line)
                qid = str(r["qid"])
                skip = excluded.get(qid, set())
                ranked = [str(d[0]) for d in r["topk"] if str(d[0]) not in skip]
                vals.append(ndcg_at_k(ranked, gold.get(qid, {}), 10))
            got = sum(vals) / len(vals)
            ok = abs(round(got, 3) - published) < 1e-9
            bad += not ok
            print(f"  {'OK  ' if ok else 'DIFF'} {run}/{task:9s} computed={got:.4f} -> {round(got,3):.3f}   paper={published:.3f}")
    print(("\nAll cells match the paper." if not bad else f"\n{bad} cells differ."))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
