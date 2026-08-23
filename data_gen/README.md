# Generating the training data

This directory builds the training mixture from nothing but the OBLIQ-Bench corpora. Everything here is
**document-to-query**: we never look at the benchmark's queries or its qrels.

The mixture has two parts, produced by two different routes:

| Rows | What | Built by |
|---|---|---|
| 149,361 | per-mechanism synthetic queries, all five tasks | stages 1–3 below |
| 5,000 | authorship kNN pairs, writing only | stage 4 below |

If you only want to *use* the data, skip all of this and download it:

```bash
huggingface-cli download DataScience-UIBK/OBLIQ-IR-Data --repo-type dataset \
    --include 'data/train/*' --local-dir obliq-ir-data
gunzip -c obliq-ir-data/data/train/obliq_ir_train.jsonl.gz > data/obliq_ir_train.jsonl
```

## What you need first

- The benchmark on disk: `python scripts/download_obliq_bench.py --out_dir work/obliq_local`
- An **instruction LM served over an OpenAI-compatible API** for stages 1–3. We used Qwen3.6-27B on vLLM.
  Point the scripts at it with `VLLM_BASE_URL` (e.g. `http://localhost:8000/v1`).
- A **GPU** for stage 4 (encoding the writing corpus with the frozen authorship encoder).

Stages 1–3 are the expensive part: roughly 10⁵ LM generations for the full mixture, a few hours on one
vLLM server. Use `--num_docs` to work on a subset while you are setting things up.

---

## Stage 1 — describe the latent attribute

```bash
python data_gen/annotate_attribute.py --task writing --concurrency 32
```

For each document, the LM writes a short description of *what the task's latent attribute looks like in
this document* — the stance behind a tweet, the proof strategy behind a solution, the stylistic fingerprint
of a passage, the rhetorical dynamic of a hearing exchange.

This is deliberately a separate step from writing the query. Asking one prompt to both analyse and write
produces queries that drift back toward summarising the document.

→ `outputs/annotations/{task}.jsonl`

Prompts: `ATTRIBUTE_SYSTEM` in `prompts.py`, one per task.

## Stage 2 — write the query through a mechanism lens

```bash
python data_gen/gen_queries.py --task writing --queries_per_doc 1 --concurrency 24
```

Conditioned on the document *and* its Stage 1 description, the LM writes a query that any other document
with the same latent attribute would satisfy — with an explicit instruction to avoid the source's named
entities and rare vocabulary.

The prompt is one of three **lenses**, matched to the query mechanism of the task:

| Lens | Tasks | Asks for |
|---|---|---|
| `QUERY_SYSTEM_DESCRIPTIVE` | Twitter, WildChat | an abstract paraphrase of an implicit property |
| `QUERY_SYSTEM_ANALOGUE` | Math, Writing | other documents sharing the abstract structure, whatever the topic |
| `QUERY_SYSTEM_TOT` | Congress | a conversational, lossy recollection with no names, dates or verbatim phrases |

Matching the lens to the mechanism is the point. A generic "write a hard query" prompt produces queries
answerable by topical overlap, which is exactly what the benchmark is designed to defeat.

→ `outputs/queries/{task}.jsonl`

Useful flags: `--num_docs` to cap the corpus, `--shard`/`--num_shards` to split across several vLLM
endpoints, `--skip_cot` to drop the reasoning trace.

## Stage 3 — mine BM25 hard negatives

```bash
python data_gen/mine_hard_negatives_fast.py --task writing
```

BM25 over the task's own corpus: take the top 200, **skip the first 20**, keep the next 4.

Skipping the head matters — the nearest BM25 neighbours of a document are often genuinely relevant under
the latent attribute, so using them as negatives teaches the model the opposite of what you want.

Anything listed in the benchmark's `forbidden_pos_ids.json` (every doc id appearing in Gold or Pooled
qrels) is excluded from positives throughout.

→ `outputs/queries/{task}.with_negs.jsonl`

## Stage 4 — the authorship kNN graph (writing only)

```bash
python data_gen/mine_luar_positives_writing.py --task writing --positives_per_anchor 3
```

The writing task is the one whose latent attribute — authorship — has **no topical footprint**. No lens can
express it, because the same author writes about different things. So instead of asking the LM, we borrow
structure from a model that already separates style from topic.

We encode the writing corpus with a frozen authorship encoder, build the exact k-nearest-neighbour graph
under cosine similarity, and emit one training row per directed edge: anchor document → neighbour document,
plus random negatives.

**Only the topology is used.** The teacher's similarity *scores* are computed and thrown away. It decides
which pairs are positive; it never says how similar they are, so the student's contrastive loss keeps full
control of the metric.

→ `outputs/queries/writing.luar_positives.jsonl` (31,167 edges at k=3 over 10,389 documents)

The paper samples 5,000 of these edges into the mixture. More is not better: the full 31k pool pushes
Writing higher but collapses Congress.

Swapping the teacher: `--teacher_model` takes any HF encoder. Before trusting a new one, check its
**kNN purity** — how often its nearest neighbours share the target attribute, against the random-pair base
rate. Ours is 45.2% vs 1.8%, a 25.4× lift. A teacher without that lift will not help.

## Stage 5 — assemble the mixture

```bash
python scripts/assemble_training_mix.py
```

Concatenates every task's `*.with_negs.jsonl` into ReasonIR-format rows and attaches the per-task
instruction prefix:

```json
{"query": ["<task instruction>", "<query text>"],
 "pos":   [["", "<positive document>"]],
 "neg":   [["", "<hard negative>"], ...],
 "task":  "writing", "doc_id": "<corpus doc id>"}
```

> Note: the training script reads **`query[1]` only**. The instruction in `query[0]` is stored for analysis
> but is not used at training or inference time — the model is not instruction-conditioned.

→ `outputs/train_jsonl/obliq_train.jsonl`, ready for `train/train_obliq_llama_lora.py`.

## Files here

| File | Role |
|---|---|
| `prompts.py` | every prompt: attribute analysis, the three query lenses, per-task instructions |
| `annotate_attribute.py` | stage 1 |
| `gen_queries.py` | stage 2 |
| `mine_hard_negatives_fast.py` | stage 3 |
| `mine_luar_positives_writing.py` | stage 4 |
| `cluster_attributes.py` | optional: clusters Stage 1 descriptions, used for near-duplicate skipping |
| `io_utils.py` | shared JSONL helpers |
