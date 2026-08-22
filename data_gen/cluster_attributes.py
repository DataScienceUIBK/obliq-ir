"""Stage B: cluster the latent attributes f(d) so that documents with
near-equivalent attribute values group together.

We use a sentence-transformer embedding (default: Qwen3-Embedding-0.6B which
is already in the user's HF cache) + agglomerative clustering on cosine
distance. This is enough to (a) deduplicate near-synonymous attribute
descriptions for cluster-aware query generation, and (b) gate hard-negative
mining (a doc in the same cluster as the positive cannot be a hard negative).

Outputs ``outputs/clusters/{task}.json`` of the form
    {"doc_id": "cluster_id"}

For Writing-Style we skip semantic clustering and use authorship as the
ground-truth cluster label (which the OBLIQ corpus exposes via corpus_track).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from io_utils import iter_jsonl  # noqa: E402


# Sentinels that indicate "no usable attribute" — those docs are kept as
# their own singleton cluster and excluded from positive generation later.
SENTINELS = {"EXPLICIT_OR_NEWS", "NO_FAILURE", ""}


def embed_texts(texts: list[str], model_name: str, batch_size: int = 128
                ) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    import torch

    model = SentenceTransformer(model_name,
                                model_kwargs={"torch_dtype": torch.bfloat16},
                                trust_remote_code=True)
    model.eval()
    embs = model.encode(texts,
                        batch_size=batch_size,
                        show_progress_bar=True,
                        normalize_embeddings=True,
                        convert_to_numpy=True)
    return embs.astype(np.float32)


def cluster_embeddings(embs: np.ndarray, distance_threshold: float
                       ) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering
    cl = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    return cl.fit_predict(embs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=["twitter", "wildchat", "math", "writing", "congress"])
    ap.add_argument("--embed_model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--distance_threshold", type=float, default=0.25,
                    help="cosine distance threshold for agglomerative clustering")
    ap.add_argument("--batch_size", type=int, default=128)
    args = ap.parse_args()

    ann_path = ROOT / "outputs" / "annotations" / f"{args.task}.jsonl"
    out_path = ROOT / "outputs" / "clusters" / f"{args.task}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.task == "writing":
        # Try to use authorship from the corpus row; only fall through to
        # semantic clustering if no author field is present anywhere.
        corpus_path = ROOT / "outputs" / "obliq_local" / args.task / "corpus.jsonl"
        any_author = False
        mapping: dict[str, str] = {}
        with open(corpus_path) as f:
            for line in f:
                row = json.loads(line)
                did = str(row.get("_id") or row.get("id"))
                lab = row.get("author") or row.get("source_post") \
                    or row.get("source_id")
                if lab:
                    any_author = True
                    mapping[did] = f"author::{lab}"
        if any_author:
            # Mark unlabeled docs as singletons for safety.
            for k in list(mapping.keys()):
                if not mapping[k]:
                    mapping[k] = f"author::singleton::{k}"
            out_path.write_text(json.dumps(mapping))
            print(f"[{args.task}] {len(mapping)} authorship cluster labels → {out_path}")
            return
        # else: fall through to semantic clustering on style fingerprints
        print(f"[{args.task}] no author field in corpus rows; using semantic "
              f"clustering on style fingerprints")

    annotations = list(iter_jsonl(ann_path))
    print(f"[{args.task}] loaded {len(annotations)} annotations")
    keep = [a for a in annotations
            if a["attribute"].strip() and a["attribute"].strip() not in SENTINELS]
    drop = [a for a in annotations if a not in keep]
    print(f"[{args.task}] usable attributes: {len(keep)}  "
          f"(dropped sentinel/empty: {len(drop)})")

    texts = [a["attribute"] for a in keep]
    embs = embed_texts(texts, args.embed_model, args.batch_size)
    labels = cluster_embeddings(embs, args.distance_threshold)

    mapping: dict[str, str] = {}
    for a, lab in zip(keep, labels):
        mapping[a["doc_id"]] = f"c{int(lab)}"
    for a in drop:
        mapping[a["doc_id"]] = "SENTINEL"

    print(f"[{args.task}] formed {len(set(labels))} clusters from {len(keep)} docs")
    out_path.write_text(json.dumps(mapping))
    print(f"[{args.task}] wrote → {out_path}")


if __name__ == "__main__":
    main()
