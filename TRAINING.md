# Training OBLIQ-IR

End to end: benchmark → training data → trained retriever → evaluation.

If you only want to *use* the model, you don't need any of this — see the README quickstart.

## 0. Setup

```bash
pip install -r requirements.txt
export OBLIQ_REPO_ROOT=$PWD
python scripts/download_obliq_bench.py --out_dir work/obliq_local
```

You also need:

- an **instruction LM on an OpenAI-compatible endpoint** (we used Qwen3.6-27B on vLLM) — for generating
  training queries and for the optional rerankers. Set `VLLM_BASE_URL`.
- a **GPU** — one is enough for data generation, encoding and evaluation; training the full mixture in one
  epoch took 40.

## 1. Training data

Either build it (see **[data_gen/README.md](data_gen/README.md)** for what each stage does and why):

```bash
for T in math twitter writing congress wildchat; do
  python data_gen/annotate_attribute.py        --task $T
  python data_gen/gen_queries.py               --task $T --queries_per_doc 1
  python data_gen/mine_hard_negatives_fast.py  --task $T
done
python data_gen/mine_luar_positives_writing.py --task writing --positives_per_anchor 3
python scripts/assemble_training_mix.py
```

…or download the exact mixture we trained on:

```bash
huggingface-cli download DataScience-UIBK/OBLIQ-IR-Data --repo-type dataset \
    --include 'data/train/*' --local-dir obliq-ir-data
gunzip -c obliq-ir-data/data/train/obliq_ir_train.jsonl.gz > data/obliq_ir_train.jsonl
```

154,361 rows: 149,361 per-mechanism synthetic queries + 5,000 authorship kNN pairs.

## 2. Train

```bash
export OBLIQ_REPO_ROOT=$PWD
export TRAIN_JSONL=data/obliq_ir_train.jsonl
sbatch --partition=<your_partition> --qos=<your_qos> scripts/train_obliq_ir_40gpu.sh
```

The launcher hardcodes no cluster settings — pass your own partition/QoS, or set `SBATCH_PARTITION` /
`SBATCH_QOS` / `SBATCH_ACCOUNT`, which sbatch reads natively. Override `PYTHON`, `TRAIN_JSONL` and
`OUTPUT_DIR` as needed.

No SLURM? Call the trainer directly and scale the batch to your hardware:

```bash
python train/train_obliq_llama_lora.py \
    --train_jsonl data/obliq_ir_train.jsonl \
    --output_dir outputs/checkpoints/my_run \
    --per_device_train_batch_size 4 --gradient_accumulation_steps 2 --mini_batch_size 1 \
    --max_seq_length 1024 --num_train_epochs 1 --learning_rate 2e-4 \
    --lora_r 16 --lora_alpha 32 --warmup_ratio 0.03 --temperature 0.02
```

| Setting | Value |
|---|---|
| Backbone | `nvidia/llama-nv-embed-reasoning-3b` |
| Adapter | LoRA r=16, α=32, dropout 0.05 on q/k/v/o/gate/up/down (~24M trainable) |
| Pooling | mean over tokens → L2 normalise → 3072-dim |
| Loss | CachedMultipleNegativesRanking, τ = 1/0.02 |
| LR | 2e-4, 3% warmup, linear decay |
| Effective batch | 4 per device × 40 GPUs × 2 accum = 320 anchors |
| Sequence length | 1024 |
| Schedule | 1 epoch, ~50 min on 40×H100 |

**Start small.** Run a few hundred rows on one GPU first to confirm the pipeline works before requesting a
large allocation — `head -n 128` on the mixture is enough, and it finishes in a couple of minutes.

## 3. Retrieve and evaluate

```bash
python rerank/save_topk.py \
    --model_path outputs/checkpoints/my_run/final_merged \
    --out_dir work/run --obliq_root work/obliq_local \
    --tasks math twitter writing congress \
    --doc_batch_size 16 --max_doc_tokens 1024

python rerank/eval_rerank.py --in_dir work/run --obliq_root work/obliq_local \
    --tasks math twitter writing congress \
    --ranking_suffix _topk.jsonl --out_json work/run/_eval.json
```

Gives NDCG@10/50 and Recall@10/50/100 under Gold and Pooled judgments.

Encoding cost is dominated by corpus size: math (3.5k docs) takes seconds, congress (214k) about 50
minutes, wildchat (508k) a few hours.

## 4. Rerank (optional)

Both rerankers need the vLLM endpoint.

```bash
# tournament reranker over the dense top-100
python rerank/tourrank_qwen.py --in_dir work/run --out_dir work/run_tr \
    --tasks math twitter congress --Y 5 --vllm_base_url $VLLM_BASE_URL

# or a single-pass listwise reranker whose prompt names the latent attribute
python rerank/listwise_task_aware.py --in_dir work/run --out_dir work/run_lw \
    --tasks math twitter congress writing --rerank_top_k 20 --vllm_base_url $VLLM_BASE_URL
```

Then score with `eval_rerank.py`, adjusting `--ranking_suffix` to `_tourrank.jsonl` / `_listwise.jsonl`.

**Reranking is not free on every task.** It helps where the latent attribute is roughly topical, and hurts
where it is orthogonal — on Writing-Style every reranker we tried moved the ranking away from style and
toward topic, so we retrieve dense-only there. Check per task before adopting one.

## 5. Merge the adapter (optional)

```bash
python scripts/merge_lora.py outputs/checkpoints/my_run_merged outputs/checkpoints/my_run/final_merged
```

Folds LoRA into the base weights so inference needs neither PEFT nor a separate base download. Note that
folding into bf16 is slightly lossy — expect movement in the third decimal versus the adapter.

Called with no second argument it merges the released adapter,
`DataScience-UIBK/OBLIQ-IR-3B-LoRA`.
