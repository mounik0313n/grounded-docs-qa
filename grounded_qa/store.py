"""Chunk store with hybrid BM25 + TF-IDF retrieval.

Chunks are persisted as JSON. The BM25 and TF-IDF indexes are rebuilt from those chunks on load
and after every change. That costs a fraction of a second for a few thousand chunks and avoids
unpickling model objects from disk.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Chunk
from .text import tokenize

RRF_K = 60  # standard reciprocal-rank-fusion constant
CANDIDATES_PER_RETRIEVER = 50


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score, only meaningful for ordering
    bm25: float
    tfidf: float  # cosine similarity in [0, 1]; used as an absolute confidence signal
    coverage: float  # share of distinct query terms that appear in the chunk


def _index_text(chunk: Chunk) -> str:
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text


class DocumentStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "index.json"
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._tokens: list[set[str]] = []
        self._bm25: BM25Okapi | None = None
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._load()

    # ---- persistence -------------------------------------------------------------------------

    def _load(self) -> None:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._chunks = [Chunk.from_dict(c) for c in data.get("chunks", [])]
        self._rebuild()

    def _save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        payload = {"version": 1, "chunks": [c.to_dict() for c in self._chunks]}
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic on POSIX and Windows

    def _rebuild(self) -> None:
        texts = [_index_text(c) for c in self._chunks]
        token_lists = [tokenize(t) for t in texts]
        self._tokens = [set(t) for t in token_lists]
        if not self._chunks or not any(token_lists):
            self._bm25 = None
            self._vectorizer = None
            self._matrix = None
            return
        self._bm25 = BM25Okapi([t or ["_"] for t in token_lists])
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(texts)

    # ---- mutation ----------------------------------------------------------------------------

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        with self._lock:
            doc_ids = {c.doc_id for c in chunks}
            self._chunks = [c for c in self._chunks if c.doc_id not in doc_ids] + list(chunks)
            self._save()
            self._rebuild()

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            before = len(self._chunks)
            self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
            if len(self._chunks) == before:
                return False
            self._save()
            self._rebuild()
            return True

    def clear(self) -> None:
        with self._lock:
            self._chunks = []
            self._save()
            self._rebuild()

    # ---- queries -----------------------------------------------------------------------------

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self._chunks:
            entry = docs.setdefault(
                c.doc_id, {"doc_id": c.doc_id, "source": c.source, "chunks": 0, "pages": set()}
            )
            entry["chunks"] += 1
            if c.page is not None:
                entry["pages"].add(c.page)
        return [
            {**d, "pages": len(d["pages"]) or None}
            for d in sorted(docs.values(), key=lambda d: d["source"].lower())
        ]

    def search(self, query: str, k: int = 4) -> list[Hit]:
        with self._lock:
            if self._bm25 is None or self._vectorizer is None:
                return []
            q_tokens = tokenize(query)
            if not q_tokens:
                return []
            q_set = set(q_tokens)

            bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
            q_vec = self._vectorizer.transform([query])
            cosines = (self._matrix @ q_vec.T).toarray().ravel()

            fused = np.zeros(len(self._chunks))
            for scores in (bm25_scores, cosines):
                order = np.argsort(-scores)[:CANDIDATES_PER_RETRIEVER]
                for rank, idx in enumerate(order):
                    if scores[idx] > 0:
                        fused[idx] += 1.0 / (RRF_K + rank + 1)

            ranked = [i for i in np.argsort(-fused) if fused[i] > 0][:k]
            return [
                Hit(
                    chunk=self._chunks[i],
                    score=float(fused[i]),
                    bm25=float(bm25_scores[i]),
                    tfidf=float(cosines[i]),
                    coverage=len(q_set & self._tokens[i]) / len(q_set),
                )
                for i in ranked
            ]
