"""Shared I/O helpers for OBLIQ data-gen."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def load_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def append_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", buffering=1) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def load_corpus(corpus_path: str | Path) -> tuple[list[str], list[str]]:
    """Return (doc_ids, doc_texts) from an OBLIQ corpus.jsonl.

    OBLIQ-Bench rows look like {"_id": "...", "text": "..."} in most splits,
    but writing/wildchat have slight variations — we try a few keys.
    """
    ids: list[str] = []
    texts: list[str] = []
    for row in iter_jsonl(corpus_path):
        did = str(row.get("_id") or row.get("id") or row.get("doc_id") or "")
        text = (row.get("text") or row.get("content") or row.get("conversation")
                or row.get("transcript") or "")
        if not did or not text:
            continue
        ids.append(did)
        texts.append(text)
    return ids, texts
