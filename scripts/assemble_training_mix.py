"""Assemble the final ReasonIR-format training jsonl.

Input  : outputs/queries/{task}.with_negs.jsonl  (one per task)
Output : outputs/train_jsonl/obliq_train.jsonl

Each output row has the same schema the existing reproduction script
(``to_reprudce.../train_reason_moderncolbert.py``) consumes after its
``process_pos_id2doc`` transformation:

    {
      "query":     [<instruction>, <query>],
      "reasoning": "<COT>",
      "pos":       [[<doc_prefix>, <pos_doc_text>]],
      "neg":       [[<doc_prefix>, <neg_doc_text>], ...],
      "task":      "<task>",
      "doc_id":    "<id>"
    }

We use a blank doc-side prefix (DOC_INSTRUCTION) and a task-specific
query-side instruction (QUERY_INSTRUCTION_BY_TASK).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "data_gen"))

from io_utils import iter_jsonl, write_jsonl  # noqa: E402
from prompts import QUERY_INSTRUCTION_BY_TASK, DOC_INSTRUCTION  # noqa: E402


TASKS = ["twitter", "wildchat", "math", "writing", "congress"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=TASKS,
                    help="subset of tasks to include")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "train_jsonl" /
                                         "obliq_train.jsonl"))
    args = ap.parse_args()

    out_rows: list[dict] = []
    for task in args.tasks:
        p = ROOT / "outputs" / "queries" / f"{task}.with_negs.jsonl"
        if not p.exists():
            print(f"[assemble] SKIP {task}: {p} missing")
            continue
        qi = QUERY_INSTRUCTION_BY_TASK[task]
        n_in = 0
        n_kept = 0
        for row in iter_jsonl(p):
            n_in += 1
            if not row.get("pos_text") or not row.get("neg"):
                continue
            out = {
                "query": [qi, row["query"]],
                "reasoning": row.get("reasoning", ""),
                "pos": [[DOC_INSTRUCTION, row["pos_text"]]],
                "neg": [[DOC_INSTRUCTION, neg] for neg in row["neg"]],
                "task": task,
                "doc_id": row["doc_id"],
            }
            out_rows.append(out)
            n_kept += 1
        print(f"[assemble] {task}: kept {n_kept}/{n_in}")

    write_jsonl(out_rows, args.out)
    print(f"[assemble] wrote {len(out_rows)} training rows → {args.out}")


if __name__ == "__main__":
    main()
