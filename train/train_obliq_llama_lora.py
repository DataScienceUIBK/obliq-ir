"""LoRA finetune nvidia/llama-nv-embed-reasoning-3b on our OBLIQ ReasonIR-format
training data, using Sentence-Transformers 4.1 + peft + CachedMultipleNegativesRankingLoss.

Library choices (vetted):
  - sentence-transformers (handles pooling, L2 normalize, contrastive loss,
    in-batch negatives, multiple hard negatives, training loop).
  - peft (LoRA adapter on attention + MLP projections).
  - CachedMultipleNegativesRankingLoss: InfoNCE with gradient caching, so we
    can use a small mini_batch_size while still seeing all negatives in the
    contrastive denominator.

Data format expected on disk (ReasonIR-flavor JSONL from our data_gen):
  {"query": [instruction, query_text],
   "pos":   [[prefix, doc_text]],
   "neg":   [[prefix, doc_text] x 4],
   ...}

After training, merges LoRA into the base model and saves a self-contained
checkpoint that the existing `eval/eval_obliq_dense.py` script can load with
no changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
# Workaround: peft >=0.18 calls _maybe_shard_state_dict_for_tp during adapter
# resume, which imports `EmbeddingParallel` from a transformers symbol that
# doesn't exist in our pinned transformers. We don't use TP, so make it a noop.
import peft.utils.save_and_load as _peft_sl
_peft_sl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
from sentence_transformers import (SentenceTransformer,
                                   SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments,
                                   models)
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers


def load_reasonir_jsonl(path: Path,
                        query_prefix: str = "query: ",
                        passage_prefix: str = "passage: ",
                        max_negatives: int = 4) -> Dataset:
    rows = []
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            q_pair = r["query"]
            q_text = q_pair[1] if isinstance(q_pair, list) and len(q_pair) >= 2 else q_pair
            pos = r["pos"][0]
            pos_text = pos[1] if isinstance(pos, list) and len(pos) >= 2 else pos
            negs = r.get("neg", [])[:max_negatives]
            row = {
                "anchor": query_prefix + q_text,
                "positive": passage_prefix + pos_text,
            }
            for i, n in enumerate(negs):
                n_text = n[1] if isinstance(n, list) and len(n) >= 2 else n
                row[f"negative_{i+1}"] = passage_prefix + n_text
            # Skip rows with too few negs (we expect 4); MNR loss tolerates fewer
            if len(negs) < max_negatives:
                # pad missing slots so all rows have same column set
                last = passage_prefix + (negs[-1][1] if negs else pos_text)
                for j in range(len(negs), max_negatives):
                    row[f"negative_{j+1}"] = last
            rows.append(row)
    print(f"[data] loaded {len(rows)} rows from {path}")
    return Dataset.from_list(rows)


def build_model(model_path: str, max_seq_length: int, dtype: torch.dtype) -> SentenceTransformer:
    word = models.Transformer(
        model_path,
        max_seq_length=max_seq_length,
        model_args={"trust_remote_code": True, "dtype": dtype},
        tokenizer_args={"trust_remote_code": True},
        config_args={"trust_remote_code": True},
    )
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
    norm = models.Normalize()
    return SentenceTransformer(modules=[word, pool, norm])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="nvidia/llama-nv-embed-reasoning-3b")
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--run_name", default="v4_llama_lora")
    ap.add_argument("--max_seq_length", type=int, default=1024)
    ap.add_argument("--per_device_train_batch_size", type=int, default=8)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=2)
    ap.add_argument("--mini_batch_size", type=int, default=2)
    ap.add_argument("--learning_rate", type=float, default=2e-4)
    ap.add_argument("--num_train_epochs", type=int, default=3)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.02,
                    help="CMNRL `scale = 1/temperature`")
    ap.add_argument("--save_merged", action="store_true", default=True,
                    help="Merge LoRA into base on save")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[load] {args.model_path}")
    dtype = torch.bfloat16
    model = build_model(args.model_path, args.max_seq_length, dtype)
    model.trust_remote_code = True

    # LoRA on attention + MLP projections — same recipe NVIDIA used in ReasonEmbed
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    model.add_adapter(lora_cfg)
    print("[lora] adapter attached")
    # Print trainable param count
    try:
        backbone = model[0].auto_model
        n_trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in backbone.parameters())
        print(f"[lora] trainable params: {n_trainable/1e6:.1f}M / {n_total/1e9:.2f}B "
              f"({100*n_trainable/n_total:.2f}%)")
    except Exception as e:
        print(f"[lora] could not introspect params: {e}")

    train_ds = load_reasonir_jsonl(Path(args.train_jsonl))

    loss = CachedMultipleNegativesRankingLoss(
        model, scale=1.0 / args.temperature, mini_batch_size=args.mini_batch_size,
    )

    targs = SentenceTransformerTrainingArguments(
        output_dir=args.output_dir,
        run_name=args.run_name,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        bf16=True,
        bf16_full_eval=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        save_only_model=True,
        save_total_limit=2,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=targs, train_dataset=train_ds, loss=loss,
    )
    print("[train] start")
    resume = os.environ.get("RESUME_FROM_CHECKPOINT", "")
    if resume:
        print(f"[train] resuming from {resume}")
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()
    print("[train] done")

    # Save merged (LoRA folded into base weights) — so eval_obliq_dense.py
    # can load it with the existing AutoModel pipeline.
    final_dir = Path(args.output_dir) / "final_merged"
    final_dir.mkdir(parents=True, exist_ok=True)
    if args.save_merged:
        try:
            backbone = model[0].auto_model
            # peft >=0.5: merge_and_unload returns a base model with LoRA folded in
            merged = backbone.merge_and_unload()
            model[0].auto_model = merged
            model.save_pretrained(str(final_dir))
            # tokenizer also
            model[0].tokenizer.save_pretrained(str(final_dir))
            print(f"[save] merged model written to {final_dir}")
        except Exception as e:
            print(f"[save] merge failed ({e}); saving adapter only")
            model.save_pretrained(str(final_dir))
    else:
        model.save_pretrained(str(final_dir))
        print(f"[save] adapter written to {final_dir}")


if __name__ == "__main__":
    main()
