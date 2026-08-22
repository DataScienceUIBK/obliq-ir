"""Microbench: encoding throughput + query latency for v7-v3 retriever.

Measures:
  - documents per second for encoding (writing corpus, a few hundred docs)
  - query encode latency (per query, batch=1)
  - top-100 cosine retrieval latency on the writing index (numpy)

Reports milliseconds + tokens/s. No vLLM involvement.
"""
from __future__ import annotations

import json
import os
import time
import os
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent   # repo root
CKPT = os.environ.get("OBLIQ_MODEL", "DataScience-UIBK/OBLIQ-IR-3B")

INSTR = "Given a prose snippet, retrieve other snippets by the same author across different topics, based on stylistic fingerprint."

# Sample a small batch of writing docs.
docs_path = ROOT / "outputs" / "obliq_local" / "writing" / "corpus.jsonl"
docs = []
with docs_path.open() as f:
    for i, line in enumerate(f):
        if i >= 256:
            break
        docs.append(json.loads(line))

# Sample a few queries.
q_path = ROOT / "outputs" / "obliq_local" / "writing" / "queries.jsonl"
queries = []
with q_path.open() as f:
    for i, line in enumerate(f):
        if i >= 50:
            break
        r = json.loads(line)
        q = r.get("query") or r.get("text") or r.get("question") or ""
        if q:
            queries.append(q)

print(f"[load] {len(docs)} docs, {len(queries)} queries; loading model")
t0 = time.time()
model = SentenceTransformer(str(CKPT), trust_remote_code=True, device="cuda:0")
model.max_seq_length = 1024
print(f"[load] model loaded in {time.time()-t0:.1f}s")

doc_texts = ["passage: " + (d.get("text") or d.get("contents") or "")[:4000] for d in docs]
query_texts = ["query: " + INSTR + " " + q for q in queries]

# --- encoding throughput ---
torch.cuda.synchronize()
t0 = time.time()
doc_emb = model.encode(doc_texts, batch_size=8, show_progress_bar=False, convert_to_numpy=True)
torch.cuda.synchronize()
enc_time = time.time() - t0
docs_per_s = len(doc_texts) / enc_time
print(f"[encode] {len(doc_texts)} docs in {enc_time:.2f}s = {docs_per_s:.1f} docs/s")

# --- per-query encode latency ---
latencies = []
for q in query_texts[:20]:
    torch.cuda.synchronize()
    t0 = time.time()
    _ = model.encode([q], batch_size=1, show_progress_bar=False, convert_to_numpy=True)
    torch.cuda.synchronize()
    latencies.append((time.time() - t0) * 1000)
q_lat_ms = float(np.median(latencies))
print(f"[encode-query] median latency = {q_lat_ms:.1f} ms")

# --- retrieval latency on a 10k corpus, simulated ---
# Build a larger random index of 10k vectors at the same dim
dim = doc_emb.shape[1]
fake_index = np.random.randn(10000, dim).astype(np.float32)
fake_index /= np.linalg.norm(fake_index, axis=1, keepdims=True)
q_vec = doc_emb[0:1]
ret_lat = []
for _ in range(50):
    t0 = time.time()
    sims = fake_index @ q_vec.T  # 10000 x 1
    top100 = np.argpartition(-sims.ravel(), 100)[:100]
    _ = sorted(top100, key=lambda i: -sims[i, 0])
    ret_lat.append((time.time() - t0) * 1000)
ret_lat_ms = float(np.median(ret_lat))
print(f"[retrieve] median top-100 latency over 10k index = {ret_lat_ms:.2f} ms")

# Report
out = {
    "encoding_docs_per_s": float(docs_per_s),
    "encoding_seq_len_max": 1024,
    "encoding_batch_size": 8,
    "encoding_doc_chars_avg": float(np.mean([len(d) for d in doc_texts])),
    "query_encode_latency_ms_median": q_lat_ms,
    "retrieval_top100_latency_ms_median": ret_lat_ms,
    "retrieval_index_size": 10000,
    "embedding_dim": int(dim),
    "device": "1xH100",
}
out_path = ROOT / "outputs" / "analysis" / "cost_microbench.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2))
print(f"[done] wrote {out_path}")
print(json.dumps(out, indent=2))
