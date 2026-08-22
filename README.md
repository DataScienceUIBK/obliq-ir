<div align="center">

# 🧭 OBLIQ-IR

### Training a Dense Retriever for Oblique Queries

*When relevance hides in a latent attribute the document barely surfaces.*

[![Model](https://img.shields.io/badge/🤗%20Model-OBLIQ--IR--3B-yellow)](https://huggingface.co/DataScience-UIBK/OBLIQ-IR-3B)
[![LoRA](https://img.shields.io/badge/🤗%20Adapter-OBLIQ--IR--3B--LoRA-yellow)](https://huggingface.co/DataScience-UIBK/OBLIQ-IR-3B-LoRA)
[![Data](https://img.shields.io/badge/🤗%20Data-OBLIQ--IR--Data-yellow)](https://huggingface.co/datasets/DataScience-UIBK/OBLIQ-IR-Data)
[![Benchmark](https://img.shields.io/badge/🧪%20Benchmark-OBLIQ--Bench-lightgrey)](https://huggingface.co/datasets/dianetc/OBLIQ-Bench)

[![Venue](https://img.shields.io/badge/EMNLP-2026-blue)](https://2026.emnlp.org/)
[![Code License](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Weights License](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-orange)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://www.python.org/)

</div>

---

## 📌 What is oblique retrieval?

Relevance is usually **topical** — the document is about what you asked. Oblique retrieval is the case where
it is not: the thing that makes a document relevant is a *latent attribute* it barely surfaces.

| Task | The latent attribute | The query looks like |
|---|---|---|
| 🐦 **Twitter-Conflict** | an implicit stance | a description of an opinion never stated outright |
| ➗ **Math Meta-Program** | the abstract proof strategy | an example problem, "find others that reason this way" |
| ✍️ **Writing-Style** | the authorial fingerprint | a prose snippet, "find this voice on other topics" |
| 🏛️ **Congress Hearings** | the rhetorical dynamic | a hazy, half-remembered recollection |

[OBLIQ-Bench](https://huggingface.co/datasets/dianetc/OBLIQ-Bench) shows the damage: pipelines built on
frontier LLMs score near zero on most of these, while the same LLMs happily *verify* relevance once a
candidate is put in front of them. **The bottleneck is first-stage search.** OBLIQ-IR is a 3B single-vector
retriever built for exactly that bottleneck.

## ⚡ Quickstart

```bash
pip install -r requirements.txt
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("DataScience-UIBK/OBLIQ-IR-3B", trust_remote_code=True)

q = model.encode(["query: "   + "A passage in the same restless, aphoristic voice as this one."])
d = model.encode(["passage: " + doc for doc in corpus])
scores = model.similarity(q, d)
```

> ⚠️ The `query: ` / `passage: ` prefixes are **required**.
> Do **not** add a task-instruction prefix — the model was neither trained nor evaluated with one.

## 📊 Results

NDCG@10 Gold. *Full* adds TourRank (Y=5) on Math/Twitter/Congress; on Writing the selected policy is the
identity, so the dense model **is** the full system there.

| Pipeline | ✍️ Writing | ➗ Math | 🐦 Twitter | 🏛️ Congress |
|---|:---:|:---:|:---:|:---:|
| BM25 | .077 | .022 | .000 | .000 |
| Qwen3-Embed-4B | .033 | .095 | .032 | .040 |
| Gemini-2-Embedding | .164 | .144 | .068 | .059 |
| GPT-5.2 Multi-Hop Agent | .061 | .161 | .141 | .183 |
| OBLIQ-IR *(no distillation)* | .096 | .148 | .158 | .196 |
| OBLIQ-IR *dense* | **.211** | .140 | .151 | .187 |
| 🏆 **OBLIQ-IR *full*** | **.211** | **.171** | **.177** | **.281** |
| *Oracle GPT-5.2 Tournament (not attainable)* | *.515* | *.279* | *.331* | *.913* |

Gains are large and significant on Writing (+0.116) and Congress (+0.085, both *p*<0.001), and marginal on
Math (*p*=0.08) and Twitter (*p*=0.06). We do not claim the fifth task, WildChat-Errors.

## 🧠 Method

Two training-time signals, mixed into **one encoder shared by all tasks**.

**1. Per-mechanism synthetic queries.** An instruction LM reads a document, writes a description of the
task's latent attribute, then writes a query through one of three lenses matched to the OBLIQ query
mechanisms — *descriptive*, *analogue*, *tip-of-the-tongue* — with four BM25 hard negatives per query.

**2. kNN-graph distillation from a frozen authorship encoder** *(writing only)*. The teacher's k=3
nearest-neighbour graph over the writing corpus supplies anchor–positive pairs. **Only the topology is
used — the teacher's similarity scores are discarded.** That transfers a style-versus-topic inductive bias
no topical lens can express, lifting Writing from .096 to **.211**.

Neither stage ever touches the OBLIQ qrels.

## ✅ Verify the paper's numbers

Every published number is recomputable from the released artifacts — no GPU needed:

```bash
huggingface-cli download DataScience-UIBK/OBLIQ-IR-Data --repo-type dataset --local-dir obliq-ir-data
python scripts/download_obliq_bench.py --out_dir work/obliq_local
python eval/verify_paper_numbers.py --runs obliq-ir-data/data/runs --obliq_root work/obliq_local
```

```
OK   obliq_ir_dense/writing      computed=0.2114 -> 0.211   paper=0.211
OK   obliq_ir_dense/math         computed=0.1403 -> 0.140   paper=0.140
...
All cells match the paper.
```

Run the retriever yourself and get the paper's ranking **bit-for-bit**:

```bash
python rerank/save_topk.py --model_path DataScience-UIBK/OBLIQ-IR-3B-LoRA \
    --out_dir work/run --obliq_root work/obliq_local --tasks math \
    --doc_batch_size 16 --max_doc_tokens 1024
python rerank/eval_rerank.py --in_dir work/run --obliq_root work/obliq_local \
    --tasks math --ranking_suffix _topk.jsonl --out_json work/run/_eval.json
# -> ndcg@10_gold = 0.1402566065886442   (identical to the paper)
```

📋 **[TESTING.md](TESTING.md)** records exactly which parts of this repo have been executed and what they
reproduce — including the full public end-to-end run above.

## 🔬 Analysis on the released runs

The published run files are *slim* (`[doc_id, score]`, no document text — 66× smaller). Every id resolves
against the public benchmark, and the analysis scripts accept **both** the slim and full formats:

```bash
python eval/per_query_failure_analysis.py \
    --dense_dir obliq-ir-data/data/runs/obliq_ir_dense \
    --rerank_dir obliq-ir-data/data/runs/obliq_ir_tourrank \
    --obliq_root work/obliq_local --out per_query.json

python eval/bootstrap_ci.py --task math \
    --ranking_a obliq-ir-data/data/runs/obliq_ir_dense/math.jsonl \
    --ranking_b obliq-ir-data/data/runs/obliq_ir_tourrank/math.jsonl
```

Need the document text back (e.g. to run a reranker)?

```bash
python scripts/rehydrate_runs.py --run obliq-ir-data/data/runs/obliq_ir_dense/writing.jsonl \
    --task writing --obliq_root work/obliq_local --out writing_full.jsonl
```

## 🗂️ Repository layout

```
data_gen/   Stage A/B query generation, prompts, BM25 negatives, authorship kNN mining
train/      the exact training script
rerank/     save_topk · tourrank · task-aware listwise · eval
eval/       dense eval · bootstrap CIs · latency · per-query · verify_paper_numbers
scripts/    download benchmark · assemble mixture · SLURM launcher · merge LoRA · rehydrate runs
```

## 🔁 Reproduce from scratch

See **[REPRODUCE.md](REPRODUCE.md)** for the full pipeline. In short:

```bash
python scripts/download_obliq_bench.py --out_dir work/obliq_local     # 1. benchmark
python data_gen/annotate_attribute.py --task $T                       # 2. latent attribute
python data_gen/gen_queries.py --task $T --queries_per_doc 1          # 3. per-mechanism query
python data_gen/mine_hard_negatives_fast.py --task $T                 # 4. BM25 negatives
python data_gen/mine_luar_positives_writing.py --task writing --positives_per_anchor 3   # 5. teacher graph
python scripts/assemble_training_mix.py                               # 6. training mixture
sbatch scripts/train_obliq_ir_40gpu.sh                                # 7. train (40×H100, ~50 min)
python rerank/save_topk.py  ...                                       # 8. retrieve
python rerank/eval_rerank.py ...                                      # 9. score
```

Stages 2–3 need an instruction LM served with vLLM; stage 5 needs the frozen authorship encoder.

## 🧩 Which model should I use?

| | [`OBLIQ-IR-3B`](https://huggingface.co/DataScience-UIBK/OBLIQ-IR-3B) | [`OBLIQ-IR-3B-LoRA`](https://huggingface.co/DataScience-UIBK/OBLIQ-IR-3B-LoRA) |
|---|---|---|
| Size | 6.1 GB | 48 MB |
| Needs the base model | no | yes (fetched automatically) |
| Reproduces the paper | within 2e-03 | **bit-for-bit** |
| Use it for | everyday use | reproducing the tables |

Folding a LoRA delta into bf16 weights is slightly lossy, so the merged model differs in the third decimal.
Both are fine to use; only the adapter is exact.

## 📄 Citation

```bibtex
@inproceedings{abdalla2026obliqir,
  title     = {{OBLIQ-IR}: Training a Dense Retriever for Oblique Queries},
  author    = {Abdalla, Mahmoud and Abdallah, Abdelrahman and Sedek, Shaimaa and Jatowt, Adam},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026}
}
```

## ⚖️ Licence

Code is **MIT** ([LICENSE](LICENSE)). Model weights and data are **CC BY-NC 4.0** — the backbone
`nvidia/llama-nv-embed-reasoning-3b` is released for non-commercial/research use and is built with
Llama 3.2, whose community licence also applies.

Retrieval by authorial fingerprint can link texts to an author across topics and venues, and so deanonymise
pseudonymous writers. The authorship encoder we distil is trained on Reddit data, and because style
correlates with demography and dialect, the distilled structure may carry those correlates. We did not audit
for this; any deployment over people's writing should.
