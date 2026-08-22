# What in this repository has actually been executed and checked

Written 2026-08-22. Every claim below is from a real run, not inspection.

## Verified end-to-end — reproduces the paper exactly

| Component | How it was tested | Result |
|---|---|---|
| `rerank/save_topk.py` + `rerank/eval_rerank.py` | ran against `DataScience-UIBK/OBLIQ-IR-3B-LoRA` pulled from the Hub, task `math` | **bit-identical to the paper**: NDCG@10 `0.1402566065886442` vs `0.1402566065886442`; 151/151 identical top-100 orderings; 151/151 bit-identical cosine scores; max score difference `0.00e+00`; all ten Gold+Pooled metrics differ by `0.0e+00` |
| `eval/verify_paper_numbers.py` | run over the released slim runs | 11/11 published cells match, using both the original benchmark copy and one freshly produced by `scripts/download_obliq_bench.py` |
| `scripts/download_obliq_bench.py` | executed; output used to re-score every run | corpus/query counts exact (twitter 72,122/281 · math 3,508/151 · writing 10,389/512 · congress 213,650/254 · wildchat 507,729/40), and the paper's numbers reproduce from it |
| `scripts/rehydrate_runs.py` | slim run → full run, then compared to the original full run file | 151/151 identical doc ids **and** identical document text; the rehydrated file scores `0.1402566065886442` |
| `eval/per_query_failure_analysis.py` | run on the released slim runs | all four paper rows exact — twitter 281/93/76/112/99, math 151/57/30/64/56, writing 512/0/0/512/137, congress 254/32/2/220/178 |
| `eval/bootstrap_ci.py` | recipe contrast on writing; rerank contrast on math | Δ `0.1158784557575973`, CI `[0.10296951, 0.12917386]`, p `0.0` — matches the stored artifact bit-for-bit; math rerank Δ `0.0310`, p `0.0066` |
| `scripts/merge_lora.py` | adapter-resolution and wrapper-file copying exercised with a Hub id | resolves the snapshot and copies all five Sentence-Transformers wrapper files |
| every `.py` in the repo | `py_compile` | all compile |

## Fully public end-to-end test (the one that matters)

Benchmark downloaded fresh from [`dianetc/OBLIQ-Bench`](https://huggingface.co/datasets/dianetc/OBLIQ-Bench)
(snapshot `4ebee29f…`), both models pulled from the Hub, this repository's code, task `math`, nothing local:

```bash
python scripts/download_obliq_bench.py --out_dir work/obliq_local
python rerank/save_topk.py --model_path DataScience-UIBK/OBLIQ-IR-3B-LoRA \
    --out_dir work/run_lora --obliq_root work/obliq_local --tasks math \
    --doc_batch_size 16 --max_doc_tokens 1024
python rerank/eval_rerank.py --in_dir work/run_lora --obliq_root work/obliq_local \
    --tasks math --ranking_suffix _topk.jsonl --out_json work/run_lora/_eval.json
```

| Metric | Paper | `OBLIQ-IR-3B-LoRA` | Δ | `OBLIQ-IR-3B` (merged) | Δ |
|---|---|---|---|---|---|
| NDCG@10 Gold | 0.1402566066 | **0.1402566066** | **0.0e+00** | 0.1406731114 | +4.2e-04 |
| NDCG@10 Pooled | 0.1781374455 | **0.1781374455** | **0.0e+00** | 0.1792674756 | +1.1e-03 |
| NDCG@50 Gold | 0.1803957151 | **0.1803957151** | **0.0e+00** | 0.1795322483 | −8.6e-04 |
| Recall@10 Gold | 0.0920432112 | **0.0920432112** | **0.0e+00** | 0.0940717298 | +2.0e-03 |
| Recall@50 Gold | 0.2608108108 | **0.2608108108** | **0.0e+00** | 0.2599158761 | −8.9e-04 |
| Recall@100 Gold | 0.4067861454 | **0.4067861454** | **0.0e+00** | 0.4067861454 | ~0 |

Ranking level: the adapter gives **151/151 identical top-100 orderings and 151/151 bit-identical cosine
scores**; the merged model gives 0/151 on both, though its top-1 agrees on every query.

**Conclusion: the released code, run against the released benchmark and the released adapter, reproduces the
paper bit-for-bit.** The merged model is within 2.0e-03 on every metric — fine for use, not for
bit-exact reproduction.

The public snapshot (`4ebee29f…`) and the older snapshot the paper was built from (`d48a6402…`) give
identical scores, so the benchmark data has not drifted.

## Runs, but does not reproduce the paper's values

| Component | Status |
|---|---|
| `eval/cost_microbench.py` | Executes correctly, but the latencies are hardware-dependent and were measured here on a **shared** GPU: 9.5 docs/s vs the paper's 52.6, query 83.7 ms vs 44.7, retrieval 0.64 ms vs 3.0. Reproducing the cost table needs an idle, dedicated H100. Treat those numbers as indicative, not exact. |

## Not executed here

These are unchanged from the code that produced the paper, but nothing in this session exercised them:

- `data_gen/*` — the Stage A/B generation pipeline needs a vLLM server hosting the 27B instruction model.
- `rerank/tourrank_qwen.py`, `rerank/listwise_task_aware.py` — same dependency.
- `train/train_obliq_llama_lora.py` and `scripts/train_obliq_ir_40gpu.sh` — need a 40-GPU allocation. The launcher was **edited** for this release (repo-relative paths, `$PYTHON`, `$OBLIQ_REPO_ROOT`) and that edit is untested.
- `scripts/merge_lora.py` end to end — the merge itself was run before the Hub-id change; only the changed part was retested.

## Run-format compatibility

The run files published on the Hub are *slim* (`[[doc_id, score], ...]`); the rerankers emit the *full*
format (`[{"doc_id","score","text"}, ...]`). `rerank/eval_rerank.py`, `eval/bootstrap_ci.py` and
`eval/per_query_failure_analysis.py` accept **either**, verified on both. `scripts/rehydrate_runs.py` converts
slim → full when a reranker needs the text.

## Numerical expectations

- **Short-document tasks** (Math, Twitter) reproduce **bit-for-bit** on identical hardware.
- **Long-document tasks** (Writing ~2.4 KB/doc, Congress ~2.6 KB/doc, both at the 1024-token cap) accumulate
  more bf16 rounding and reproduce to within **0.0006 NDCG@10** across GPU generations. Congress Recall@50
  can move ~0.012 because that task has one gold document per query over 254 queries, so a single query is
  worth 0.0039.
- The **merged** model (`OBLIQ-IR-3B`) is not bit-identical to the **adapter** (`OBLIQ-IR-3B-LoRA`): folding
  `W + BA·scaling` into bf16 is lossy. Math NDCG@10 0.1407 vs 0.1403, Twitter 0.1516 vs 0.1508. Use the
  adapter to reproduce the paper exactly.
