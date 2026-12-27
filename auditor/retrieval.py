"""Hybrid search: dense + BM25-style sparse vectors, fused in Qdrant, then reranked."""

import logging
import re
from collections import Counter
from functools import cached_property
from hashlib import sha256
from typing import Protocol
from zlib import crc32

import numpy as np
from qdrant_client import QdrantClient, models

from auditor.config import settings
from auditor.graph import LegalGraph
from auditor.schemas import Provision

log = logging.getLogger(__name__)

STOP = set(
    "a an and are as at be by for from in is it its of on or that the this to was which with shall such any".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class Models(Protocol):
    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]: ...
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedModels:
    """Small ONNX models: they run on CPU and are downloaded once."""

    @cached_property
    def _dense(self):
        from fastembed import TextEmbedding

        return TextEmbedding(settings.dense_model)

    @cached_property
    def _cross(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(settings.rerank_model)

    def embed(self, texts, query=False):
        vectors = self._dense.query_embed(texts) if query else self._dense.embed(texts)
        return [v.tolist() for v in vectors]

    def rerank(self, query, texts):
        return list(self._cross.rerank(query, texts))


class Retriever:
    def __init__(self, provisions: list[Provision], models_: Models | None = None):
        self.provisions = provisions
        self.graph = LegalGraph(provisions)
        self.by_id = self.graph.by_id
        self.models = models_ or FastEmbedModels()
        self.cache = models_ is None
        self._index()

    @staticmethod
    def _document(p: Provision) -> str:
        return f"{p.id} {p.title}. {p.text}"

    def _sparse(self, text: str, query: bool = False) -> models.SparseVector:
        counts = Counter(crc32(t.encode()) for t in tokenize(text))
        if query:
            values = [1.0] * len(counts)
        else:  # BM25 term saturation and length normalisation; Qdrant applies IDF
            length = sum(counts.values())
            values = [c * 2.2 / (c + 1.2 * (0.25 + 0.75 * length / self._avg_len)) for c in counts.values()]
        return models.SparseVector(indices=list(counts), values=values)

    def _document_vectors(self, docs: list[str]) -> list[list[float]]:
        """Embed the law once and keep the result, so later starts are fast."""
        key = sha256("\n".join([settings.dense_model, *docs]).encode()).hexdigest()
        path = settings.vectors_path
        if self.cache and path.exists():
            with np.load(path) as saved:
                if str(saved["key"]) == key:
                    return saved["vectors"].astype(float).tolist()
        vectors = self.models.embed(docs)
        if self.cache:
            try:
                np.savez_compressed(path, key=key, vectors=np.array(vectors, dtype=np.float16))
            except OSError:
                log.warning("Could not save %s", path)
        return vectors

    def _index(self) -> None:
        docs = [self._document(p) for p in self.provisions]
        self._avg_len = max(1.0, sum(len(tokenize(d)) for d in docs) / len(docs))
        self.keyword_only = settings.search_mode == "keyword"
        dense: list[list[float]] = [[1.0]] * len(docs)
        if not self.keyword_only:
            try:
                dense = self._document_vectors(docs)
                self.models.embed(["warm up"], query=True)
                self.models.rerank("warm up", ["warm up"])
            except Exception:
                if settings.search_mode == "hybrid":
                    raise
                log.exception("Search models unavailable: using keyword search only")
                self.keyword_only, dense = True, [[1.0]] * len(docs)
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "act",
            vectors_config={"dense": models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.upsert(
            "act",
            [
                models.PointStruct(id=i, vector={"dense": v, "sparse": self._sparse(d)}, payload={"id": p.id})
                for i, (p, d, v) in enumerate(zip(self.provisions, docs, dense, strict=True))
            ],
        )

    def _hits(self, result) -> list[Provision]:
        return [self.by_id[h.payload["id"]] for h in result.points]

    def keyword(self, query: str, k: int | None = None) -> list[Provision]:
        vector = self._sparse(query, query=True)
        if not vector.indices:
            return []
        return self._hits(self.client.query_points("act", query=vector, using="sparse", limit=k or settings.top_k))

    def dense(self, query: str, k: int | None = None) -> list[Provision]:
        """Plain vector search: the baseline."""
        if self.keyword_only:
            raise RuntimeError("Vector search needs the embedding model")
        vector = self.models.embed([query], query=True)[0]
        return self._hits(self.client.query_points("act", query=vector, using="dense", limit=k or settings.top_k))

    def hybrid(self, query: str, k: int | None = None, rerank: bool = True) -> list[Provision]:
        k = k or settings.top_k
        if self.keyword_only:
            return self.keyword(query, k)
        pool = max(24, 3 * k) if rerank else k
        candidates = self._hits(
            self.client.query_points(
                "act",
                prefetch=[
                    models.Prefetch(query=self.models.embed([query], query=True)[0], using="dense", limit=40),
                    models.Prefetch(query=self._sparse(query, query=True), using="sparse", limit=40),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=pool,
            )
        )
        if not rerank or not candidates:
            return candidates[:k]
        scores = self.models.rerank(query, [self._document(p) for p in candidates])
        ranked = sorted(zip(scores, range(len(candidates)), strict=True), key=lambda s: (-s[0], s[1]))
        return [candidates[i] for _, i in ranked[:k]]

    def get(self, ids: list[str]) -> list[Provision]:
        return [self.by_id[i] for i in ids if i in self.by_id]

    def text(self, provision_id: str) -> str:
        found = self.by_id.get(provision_id)
        return found.text if found else ""
