from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from qdrant_client import models

from app.config import Settings
from app.retrieval import Retriever, reciprocal_rank_fusion
from app.schemas import ExternalServiceError, RetrievedChunk


@dataclass
class _FakeScoredPoint:
    id: str
    score: float
    payload: dict[str, Any]


@dataclass
class _FakeQueryResponse:
    points: list[_FakeScoredPoint]


class _FakeQdrantClient:
    def __init__(
        self,
        dense_points: list[_FakeScoredPoint] | None = None,
        sparse_points: list[_FakeScoredPoint] | None = None,
        fail: bool = False,
    ) -> None:
        self.dense_points = dense_points or []
        self.sparse_points = sparse_points or []
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def query_points(
        self,
        collection_name: str,
        query: Any,
        using: str,
        limit: int,
        with_payload: bool = True,
    ) -> _FakeQueryResponse:
        self.calls.append(
            {
                "collection_name": collection_name,
                "using": using,
                "limit": limit,
                "with_payload": with_payload,
            }
        )
        if self.fail:
            raise ConnectionError("qdrant connection refused")
        if using == "dense":
            return _FakeQueryResponse(points=self.dense_points[:limit])
        return _FakeQueryResponse(points=self.sparse_points[:limit])


class _FakeEmbedder:
    def __init__(self) -> None:
        self.dense_calls = 0
        self.sparse_calls = 0

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        self.dense_calls += 1
        return [[0.1] * 384 for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        self.sparse_calls += 1
        return [models.SparseVector(indices=[1], values=[1.0]) for _ in texts]


class _FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, [c.source for c in chunks], top_k))
        # Promote crashloopbackoff.md to rank 1 to prove reranker controls final order
        ordered = sorted(
            chunks,
            key=lambda c: (1 if c.source == "crashloopbackoff.md" else 0, c.score),
            reverse=True,
        )
        return [
            RetrievedChunk(
                text=c.text,
                source=c.source,
                section=c.section,
                score=0.95 - idx * 0.1,
            )
            for idx, c in enumerate(ordered[:top_k])
        ]


def _point(pid: str, source: str, section: str, text: str, score: float) -> _FakeScoredPoint:
    return _FakeScoredPoint(
        id=pid,
        score=score,
        payload={"source": source, "section": section, "text": text},
    )


def test_dense_only_retrieval_skips_sparse_and_rerank() -> None:
    dense_points = [
        _point(f"p{i}", f"doc{i}.md", f"Sec {i}", f"Body {i}", 0.9 - i * 0.05)
        for i in range(6)
    ]
    client = _FakeQdrantClient(dense_points=dense_points)
    embedder = _FakeEmbedder()
    reranker = _FakeReranker()
    retriever = Retriever(
        settings=Settings(),
        client=client,
        embedder=embedder,
        reranker=reranker,
    )

    results = retriever.retrieve("oomkilled", mode="dense_only")

    assert len(results) == 4
    assert [r.source for r in results] == ["doc0.md", "doc1.md", "doc2.md", "doc3.md"]
    assert embedder.dense_calls == 1
    assert embedder.sparse_calls == 0
    assert reranker.calls == []
    assert len(client.calls) == 1
    assert client.calls[0]["using"] == "dense"
    assert client.calls[0]["limit"] == 4


def test_hybrid_rerank_fuses_candidates_and_reranks_top_4() -> None:
    dense_points = [
        _point(f"d{i}", f"dense{i}.md", f"Dense {i}", f"Dense text {i}", 0.9 - i * 0.05)
        for i in range(10)
    ]
    sparse_points = [
        _point("s0", "crashloopbackoff.md", "Exit Code 137", "Exit 137 is SIGKILL", 12.0),
        _point("d0", "dense0.md", "Dense 0", "Dense text 0", 10.0),
    ] + [
        _point(f"s{i}", f"sparse{i}.md", f"Sparse {i}", f"Sparse text {i}", 9.0 - i * 0.2)
        for i in range(1, 10)
    ]

    client = _FakeQdrantClient(dense_points=dense_points, sparse_points=sparse_points)
    embedder = _FakeEmbedder()
    reranker = _FakeReranker()
    retriever = Retriever(
        settings=Settings(),
        client=client,
        embedder=embedder,
        reranker=reranker,
    )

    results = retriever.retrieve("exit code 137", mode="hybrid_rerank")

    assert embedder.dense_calls == 1
    assert embedder.sparse_calls == 1
    assert [c["using"] for c in client.calls] == ["dense", "sparse"]
    assert all(c["limit"] == 10 for c in client.calls)
    assert len(reranker.calls) == 1
    assert len(results) == 4
    assert results[0].source == "crashloopbackoff.md"
    assert results[0].section == "Exit Code 137"
    assert results[0].score == pytest.approx(0.95)


def test_reciprocal_rank_fusion_boosts_shared_documents() -> None:
    shared = RetrievedChunk(text="Shared", source="a.md", section="S1", score=0.8)
    dense_only = RetrievedChunk(text="DenseOnly", source="b.md", section="S2", score=0.9)
    sparse_only = RetrievedChunk(text="SparseOnly", source="c.md", section="S3", score=15.0)

    fused = reciprocal_rank_fusion(
        dense_hits=[dense_only, shared],
        sparse_hits=[sparse_only, shared],
        rrf_k=60,
    )

    assert fused[0].source == "a.md"
    assert fused[0].score == pytest.approx(2.0 / 62.0)


def test_retrieval_wraps_qdrant_failure_as_external_service_error() -> None:
    retriever = Retriever(
        settings=Settings(),
        client=_FakeQdrantClient(fail=True),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
    )

    with pytest.raises(ExternalServiceError, match="Qdrant"):
        retriever.retrieve("crashloop", mode="dense_only")
