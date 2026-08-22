# Reproducing OBLIQ-IR

Two levels: **verify** the published numbers from the released artifacts (minutes, CPU only), or
**rebuild** the model from scratch (GPU cluster, roughly a day end to end).

---

## Level 1 — verify the paper's numbers (CPU, ~10 minutes)

```bash
pip install -r requirements.txt
huggingface-cli download DataScience-UIBK/OBLIQ-IR-Data --repo-type dataset --local-dir obliq-ir-data
python scripts/download_obliq_bench.py --out_dir outputs/obliq_local
python eval/verify_paper_numbers.py --runs obliq-ir-data/data/runs --obliq_root outputs/obliq_local
```

This recomputes NDCG@10 from the released rankings and diffs against the published values. It exits
non-zero if anything disagrees.

The run files are *slim* (`[doc_id, score]`, no document text — 66× smaller). Every id resolves against the
public benchmark, so restore the full format whenever a reranker needs it:

```bash
python scripts/rehydrate_runs.py --run obliq-ir-data/data/runs/obliq_ir_dense/writing.jsonl \
    --task writing --obliq_root outputs/obliq_local --out writing_full.jsonl
```

## Level 2 — re-run retrieval with the released model (1 GPU)

```bash
python rerank/save_topk.py \
    --model_path DataScience-UIBK/OBLIQ-IR-3B \
    --out_dir runs/obliq_ir_dense \
    --tasks math twitter writing congress \
    --doc_batch_size 16 --max_doc_tokens 1024

python rerank/eval_rerank.py --in_dir runs/obliq_ir_dense \
    --tasks math twitter writing congress \
    --ranking_suffix _topk.jsonl --out_json runs/obliq_ir_dense/_eval.json
```

**On reproducibility.** On identical hardware the two short-document tasks come back *bit-for-bit* — same
top-100 documents, same order, same cosine scores. The two long-document tasks (Writing ~2.4 KB/doc,
Congress ~2.6 KB/doc, both at the 1024-token cap) accumulate more bf16 rounding and reproduce to within
0.0006 NDCG@10 (Writing 0.00015, Congress 0.00056). Expect third-decimal movement there across GPU
generations; Congress Recall@50 can move ~0.012 because that task has one gold document per query over only
254 queries, so each query is worth 0.0039.

---

## Level 3 — rebuild the training data and model

### Stage 0 — prerequisites

- An instruction LM served with vLLM for stages 2–3 and for the rerankers (we used a 27B open model).
- The frozen authorship encoder for stage 5 (`rrivera1849/LUAR-MUD`).
- `nvidia/llama-nv-embed-reasoning-3b` as the retriever backbone.

### Stage 1 — benchmark

```bash
python scripts/download_obliq_bench.py --out_dir outputs/obliq_local
```
Gives `outputs/obliq_local/<task>/{corpus,queries}.jsonl`, `qrels.tsv`, `qrels_pool.tsv`,
`per_query_excluded_ids.json` and `forbidden_pos_ids.json`. That last file is the anti-leakage list: every
doc id appearing in Gold or Pooled qrels, which mining must never select as a positive.

### Stages 2–3 — per-mechanism synthetic queries

```bash
for T in math twitter writing congress wildchat; do
  python data_gen/annotate_attribute.py --task $T          # describe the latent attribute
  python data_gen/gen_queries.py --task $T --queries_per_doc 1   # write the query through its lens
done
```
The lens is chosen per task: *descriptive* (Twitter), *analogue* (Math, Writing), *tip-of-the-tongue*
(Congress). Prompts are in `data_gen/prompts.py`.

### Stage 4 — BM25 hard negatives

```bash
for T in math twitter writing congress wildchat; do
  python data_gen/mine_hard_negatives_fast.py --task $T
done
```
Top-200 by BM25, skip the first 20 (they are often false negatives), take the next 4. Anything in
`forbidden_pos_ids.json` is skipped.

### Stage 5 — the authorship kNN graph (writing only)

```bash
python data_gen/mine_luar_positives_writing.py --task writing --positives_per_anchor 3
```
Encodes the writing corpus with the frozen authorship encoder, builds the exact k=3 nearest-neighbour graph,
and emits one training row per directed edge (31,167 rows). **Only the topology is kept** — the teacher's
similarity scores are discarded. The paper samples 5,000 of these edges into the mixture.

### Stage 6 — assemble the mixture

```bash
python scripts/assemble_training_mix.py
```
Produces the 154,361-row ReasonIR-format file (= 149,361 synthetic + 5,000 authorship pairs). This is the
file published as `data/train/obliq_ir_train.jsonl.gz`; use it directly to skip stages 2–6.

### Stage 7 — train

```bash
# supply your own partition/QoS -- the launcher hardcodes no cluster settings
export OBLIQ_REPO_ROOT=$PWD
sbatch --partition=<your_partition> --qos=<your_qos> scripts/train_obliq_ir_40gpu.sh
```

| | |
|---|---|
| Backbone | `nvidia/llama-nv-embed-reasoning-3b` |
| Adapter | LoRA r=16, α=32, dropout 0.05 on q/k/v/o/gate/up/down (~24M params) |
| Pooling | mean over tokens, then L2 normalise (3072-dim) |
| Loss | CachedMultipleNegativesRankingLoss, τ = 1/0.02 |
| LR | 2e-4, 3% warmup, **linear** decay |
| Batch | 4 per device × 40 GPUs × 2 grad-accum = **320** anchors |
| Seq length | 1024 (both sides at training; queries truncated to 256 at eval) |
| Schedule | 1 epoch, 40× H100, ~50 minutes |

Note the training script reads `query[1]` only — the per-task instruction stored in `query[0]` is **not**
used, at training or at inference.

### Stage 8 — merge the adapter (optional)

```bash
python scripts/merge_lora.py outputs/checkpoints/obliq_ir_3b_merged
```
Produces standalone weights so no PEFT/base download is needed at inference.

### Stage 9 — retrieve, rerank, score

```bash
python rerank/save_topk.py --model_path <ckpt> --out_dir runs/dense --tasks math twitter writing congress

# TourRank Y=5 on the three topical tasks (needs the vLLM endpoint)
python rerank/tourrank_qwen.py --in_dir runs/dense --out_dir runs/tourrank \
    --tasks math twitter congress --Y 5 --vllm_base_url http://<host>:8000/v1

python rerank/eval_rerank.py --in_dir runs/tourrank --tasks math twitter congress \
    --ranking_suffix _tourrank.jsonl --out_json runs/tourrank/_eval.json
```

Writing is dense-only by policy — every reranker we tried moves it toward topic and away from style.

### Analysis

```bash
python eval/bootstrap_ci.py --ranking_a <baseline> --ranking_b <system> --task <task>   # 10k resamples, seed 0
python eval/per_query_failure_analysis.py
python eval/cost_microbench.py
```
