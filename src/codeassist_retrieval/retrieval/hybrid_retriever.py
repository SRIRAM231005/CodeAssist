from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Mapping, Sequence

from ..chunking.models import Chunk, RetrievalResult
from ..chunking.tokenization import code_tokens
from ..chunking.treesitter_chunker import embedding_text, is_retrieval_candidate

RRF_K = 60
RRF_MIN_SCORE = 0.015
TOP_K_RETRIEVAL = 8


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = [c for c in chunks if is_retrieval_candidate(c)]
        self.k1, self.b = k1, b
        self.docs = [Counter(t.casefold() for t in c.bm25_tokens) for c in self.chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(doc.keys())

    def search(self, terms: Sequence[str], limit: int | None = None) -> list[tuple[Chunk, float]]:
        qfreq = Counter(t.casefold() for t in terms if t.strip())
        if not qfreq or not self.chunks:
            return []
        n = len(self.chunks)
        scores = [0.0] * n
        for term, qf in qfreq.items():
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            qweight = 1 + math.log(qf)
            for i, doc in enumerate(self.docs):
                tf = doc.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / max(self.avgdl, 1e-9))
                scores[i] += qweight * idf * tf * (self.k1 + 1) / denom
        ranked = [(self.chunks[i], score) for i, score in enumerate(scores) if score > 0]
        ranked.sort(key=lambda item: (-item[1], item[0].start_line))
        return ranked if limit is None else ranked[:limit]


class HybridRetriever:
    """Dense query-only CodeBERT plus lexical query/error-term BM25 and RRF."""

    def __init__(self, embed_query: Callable[[str], Sequence[float]] | None,
                 embed_documents: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None,
                 top_k: int = TOP_K_RETRIEVAL, rrf_k: int = RRF_K,
                 min_score: float = RRF_MIN_SCORE):
        self.embed_query = embed_query
        self.embed_documents = embed_documents
        self.top_k, self.rrf_k, self.min_score = top_k, rrf_k, min_score
        self.anchor_chunks: list[Chunk] = []
        self.last_status: dict[str, str] = {}
        self.last_document_embeddings: dict[str, list[float]] = {}

    @staticmethod
    def _fallback_results(candidates: Sequence[Chunk], focus_line: int | None,
                          top_k: int) -> list[RetrievalResult]:
        def sort_key(chunk: Chunk) -> tuple[int, int]:
            if focus_line is None:
                return (chunk.start_line, chunk.start_line)
            if chunk.start_line <= focus_line <= chunk.end_line:
                distance = 0
            else:
                distance = min(abs(chunk.start_line - focus_line), abs(chunk.end_line - focus_line))
            return (distance, chunk.start_line)

        ordered = sorted(candidates, key=sort_key)
        return [RetrievalResult(c, None, source="source_fallback") for c in ordered[:top_k]]

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        if len(a) != len(b) or not a:
            raise ValueError("Embedding dimensions do not match")
        dot = sum(x * y for x, y in zip(a, b))
        na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(y*y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    def retrieve(self, query: str, chunks: Sequence[Chunk], focus_line: int | None = None,
                 error_terms: Sequence[str] = (),
                 document_embeddings: Mapping[str, Sequence[float]] | None = None) -> list[RetrievalResult]:
        self.last_status = {}
        self.last_document_embeddings = {}
        self.anchor_chunks = [c for c in chunks if c.chunk_type.value in {"header", "imports"}]
        candidates = [c for c in chunks if is_retrieval_candidate(c)]
        if not candidates:
            self.last_status = {"dense": "not_run", "sparse": "not_run"}
            return []
        dense: list[Chunk] = []
        sparse: list[Chunk] = []
        dense_ok = sparse_ok = False
        if self.embed_query and self.embed_documents:
            try:
                if document_embeddings is not None and all(c.chunk_id in document_embeddings for c in candidates):
                    vectors = [document_embeddings[c.chunk_id] for c in candidates]
                else:
                    vectors = self.embed_documents([embedding_text(c) for c in candidates])
                query_vector = self.embed_query(query)  # Never append log terms here.
                if len(vectors) != len(candidates):
                    raise ValueError("Embedder returned a mismatched batch length")
                self.last_document_embeddings = {
                    chunk.chunk_id: [float(value) for value in vector]
                    for chunk, vector in zip(candidates, vectors)
                }
                scored = [(chunk, self._cosine(query_vector, vector))
                          for chunk, vector in zip(candidates, vectors)]
                # Zero cosine scores contain no semantic ranking signal. Do not
                # let an arbitrary source-order rank masquerade as dense retrieval.
                informative = [(chunk, score) for chunk, score in scored if score != 0.0]
                dense = [chunk for chunk, _ in sorted(
                    informative, key=lambda pair: (-pair[1], pair[0].start_line))]
                dense_ok = bool(dense)
            except Exception:
                dense_ok = False
        self.last_status["dense"] = "available" if dense_ok else (
            "unavailable" if self.embed_query and self.embed_documents else "not_configured")
        try:
            terms = code_tokens(query)
            for error_term in error_terms:
                terms.extend(code_tokens(error_term))
            sparse = [c for c, _ in BM25Index(candidates).search(terms)]
            sparse_ok = True
        except Exception:
            sparse_ok = False
        self.last_status["sparse"] = "available" if sparse_ok else "unavailable"
        if dense_ok and sparse_ok:
            dr = {c.chunk_id: i for i, c in enumerate(dense, 1)}
            sr = {c.chunk_id: i for i, c in enumerate(sparse, 1)}
            fused = []
            for chunk in candidates:
                d, s = dr.get(chunk.chunk_id), sr.get(chunk.chunk_id)
                score = (1 / (self.rrf_k + d) if d else 0) + (1 / (self.rrf_k + s) if s else 0)
                if score >= self.min_score:
                    fused.append(RetrievalResult(chunk, score, d, s))
            fused.sort(key=lambda r: (-r.score, r.chunk.start_line))
            if fused:
                return fused[:self.top_k]
            # No matches or all scores below the initial threshold is a
            # retrieval miss, not a reason to return an empty context.
            return self._fallback_results(candidates, focus_line, self.top_k)
        if dense_ok:
            return [RetrievalResult(c, None, rank, None, "dense")
                    for rank, c in enumerate(dense[:self.top_k], 1)]
        if sparse_ok:
            if sparse:
                return [RetrievalResult(c, None, None, rank, "bm25")
                        for rank, c in enumerate(sparse[:self.top_k], 1)]
        return self._fallback_results(candidates, focus_line, self.top_k)
