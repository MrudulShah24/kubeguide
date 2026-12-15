from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingest import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, FastEmbedder
from app.schemas import ExternalServiceError, RetrievalMode, RetrievedChunk
from app.telemetry import set_span_attributes, traced_span

DEFAULT_TOP_K = 4
DEFAULT_CANDIDATE_K = 10
DEFAULT_RRF_K = 60


class EmbedderProtocol(Protocol):
    """Interface for dense + sparse query embedding."""

    def embed_dense(self, texts: list[str]) -> list[list[float]]: ...

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]: ...


class RerankerProtocol(Protocol):
    """Interface for cross-encoder reranking."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class FlashRankReranker:
    """Thin adapter around FlashRank CPU cross-encoder reranker."""

    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
    ) -> None:
        from flashrank import Ranker

        resolved_cache = cache_dir or str(Path.home() / ".cache" / "flashrank")
        Path(resolved_cache).mkdir(parents=True, exist_ok=True)
        try:
            self._ranker = Ranker(model_name=model_name, cache_dir=resolved_cache)
        except Exception as exc:
            raise ExternalServiceError(
                f"Failed to initialize FlashRank model '{model_name}': {type(exc).__name__}"
            ) from exc

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_k <= 0:
            return []

        from flashrank import RerankRequest

        passages = [
            {
                "id": idx,
                "text": chunk.text,
                "meta": {"source": chunk.source, "section": chunk.section},
            }
            for idx, chunk in enumerate(chunks)
        ]
        try:
            ranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        except Exception as exc:
            raise ExternalServiceError(
                f"FlashRank reranking failed: {type(exc).__name__}"
            ) from exc

        results: list[RetrievedChunk] = []
        for item in ranked[:top_k]:
            meta = item.get("meta") or {}
            results.append(
                RetrievedChunk(
                    text=str(item["text"]),
                    source=str(meta.get("source", "")),
                    section=str(meta.get("section", "")),
                    score=float(item["score"]),
                )
            )
        return results


def reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    sparse_hits: list[RetrievedChunk],
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Combine dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[tuple[str, str, str], float] = {}
    docs_by_key: dict[tuple[str, str, str], RetrievedChunk] = {}

    for hits in (dense_hits, sparse_hits):
        for rank, chunk in enumerate(hits, start=1):
            key = (chunk.source, chunk.section, chunk.text)
            docs_by_key.setdefault(key, chunk)
            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

    ordered_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [
        RetrievedChunk(
            text=docs_by_key[key].text,
            source=docs_by_key[key].source,
            section=docs_by_key[key].section,
            score=scores[key],
        )
        for key in ordered_keys
    ]


def _chunk_telemetry_attrs(chunks: list[RetrievedChunk], score_type: str) -> dict[str, Any]:
    return {
        "kubeguide.retrieval.doc_count": len(chunks),
        "kubeguide.retrieval.sources": [c.source for c in chunks],
        "kubeguide.retrieval.scores": [round(float(c.score), 4) for c in chunks],
        "kubeguide.retrieval.score_type": score_type,
    }


class Retriever:
    """Qdrant retriever supporting dense_only and hybrid_rerank modes."""

    def __init__(
        self,
        settings: Settings,
        client: QdrantClient | Any | None = None,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self._settings = settings
        self._client = client
        self._embedder = embedder
        self._reranker = reranker
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def _get_client(self) -> QdrantClient | Any:
        if self._client is None:
            self._client = QdrantClient(url=self._settings.qdrant_url)
        return self._client

    def _get_embedder(self) -> EmbedderProtocol:
        if self._embedder is None:
            try:
                self._embedder = FastEmbedder(
                    dense_model=self._settings.dense_model,
                    sparse_model=self._settings.sparse_model,
                )
            except Exception as exc:
                raise ExternalServiceError(
                    f"Failed to load FastEmbed models: {type(exc).__name__}"
                ) from exc
        return self._embedder

    def _get_reranker(self) -> RerankerProtocol:
        if self._reranker is None:
            self._reranker = FlashRankReranker(model_name=self._settings.rerank_model)
        return self._reranker

    def _search_qdrant(
        self,
        query_vector: Any,
        using: str,
        limit: int,
    ) -> list[RetrievedChunk]:
        client = self._get_client()
        try:
            response = client.query_points(
                collection_name=self._settings.qdrant_collection,
                query=query_vector,
                using=using,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise ExternalServiceError(
                f"Qdrant retrieval failed ({using}): {type(exc).__name__}"
            ) from exc

        chunks: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    text=str(payload.get("text", "")),
                    source=str(payload.get("source", "")),
                    section=str(payload.get("section", "")),
                    score=float(point.score),
                )
            )
        return chunks

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using either dense_only or hybrid_rerank."""
        with traced_span(
            "retrieve",
            {"kubeguide.retrieval.mode": mode},
        ) as retrieve_span:
            embedder = self._get_embedder()

            with traced_span("dense_search", {"kubeguide.retrieval.limit": self.top_k if mode == "dense_only" else self.candidate_k}) as dense_span:
                try:
                    dense_vector = embedder.embed_dense([query])[0]
                except Exception as exc:
                    raise ExternalServiceError(
                        f"Dense embedding failed: {type(exc).__name__}"
                    ) from exc
                dense_limit = self.top_k if mode == "dense_only" else self.candidate_k
                dense_hits = self._search_qdrant(
                    query_vector=dense_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=dense_limit,
                )
                set_span_attributes(dense_span, _chunk_telemetry_attrs(dense_hits, "cosine"))

            if mode == "dense_only":
                set_span_attributes(retrieve_span, _chunk_telemetry_attrs(dense_hits, "cosine"))
                return dense_hits

            with traced_span("sparse_search", {"kubeguide.retrieval.limit": self.candidate_k}) as sparse_span:
                try:
                    sparse_vector = embedder.embed_sparse([query])[0]
                except Exception as exc:
                    raise ExternalServiceError(
                        f"Sparse BM25 embedding failed: {type(exc).__name__}"
                    ) from exc
                sparse_hits = self._search_qdrant(
                    query_vector=sparse_vector,
                    using=SPARSE_VECTOR_NAME,
                    limit=self.candidate_k,
                )
                set_span_attributes(sparse_span, _chunk_telemetry_attrs(sparse_hits, "bm25"))

            with traced_span("reciprocal_rank_fusion", {"kubeguide.retrieval.rrf_k": self.rrf_k}) as rrf_span:
                fused = reciprocal_rank_fusion(
                    dense_hits=dense_hits,
                    sparse_hits=sparse_hits,
                    rrf_k=self.rrf_k,
                )
                set_span_attributes(rrf_span, _chunk_telemetry_attrs(fused, "rrf"))

            if not fused:
                set_span_attributes(
                    retrieve_span,
                    _chunk_telemetry_attrs([], "flashrank_cross_encoder"),
                )
                return []

            with traced_span("flashrank_rerank", {"kubeguide.retrieval.candidate_count": len(fused)}) as rerank_span:
                reranked = self._get_reranker().rerank(
                    query=query,
                    chunks=fused,
                    top_k=self.top_k,
                )
                set_span_attributes(
                    rerank_span,
                    _chunk_telemetry_attrs(reranked, "flashrank_cross_encoder"),
                )

            set_span_attributes(
                retrieve_span,
                _chunk_telemetry_attrs(reranked, "flashrank_cross_encoder"),
            )
            return reranked
