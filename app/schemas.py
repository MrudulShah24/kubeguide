from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid_rerank", "dense_only"]


class ExternalServiceError(RuntimeError):
    """Raised when an external dependency (Qdrant, embeddings, reranker, Gemini) fails."""

    def __init__(
        self,
        message: str,
        *,
        operation: str | None = None,
        status_code: int | None = None,
        attempts: int = 1,
        error_category: str = "provider_error",
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.status_code = status_code
        self.attempts = attempts
        self.error_category = error_category


class IngestResponse(BaseModel):
    """Response contract for POST /ingest."""

    files_indexed: int
    chunks_upserted: int


class AskRequest(BaseModel):
    """Request contract for POST /ask."""

    question: str = Field(..., min_length=1)
    mode: RetrievalMode = "hybrid_rerank"


class Citation(BaseModel):
    """Source citation attached to an answer."""

    source: str
    section: str
    score: float


class AskResponse(BaseModel):
    """Response contract for POST /ask."""

    answer: str
    abstained: bool
    rewritten_query: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: int = Field(..., ge=0)


class HealthResponse(BaseModel):
    """Response contract for GET /health."""

    status: str
    qdrant: str


class ChunkMetadata(BaseModel):
    """Metadata stored alongside each indexed runbook chunk."""

    source: str
    section: str
    chunk_index: int
    content_hash: str


class DocumentChunk(BaseModel):
    """A single heading-aware chunk ready for embedding and upsert."""

    id: str
    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """Retrieved document chunk with similarity or rerank score."""

    text: str
    source: str
    section: str
    score: float


class AgentState(BaseModel):
    """Explicit LangGraph state schema for KubeGuide."""

    question: str
    mode: RetrievalMode = "hybrid_rerank"
    route: Literal["direct", "retrieve"] = "retrieve"
    rewritten_query: str | None = None
    rewrite_attempts: int = 0
    retrieved_docs: list[RetrievedChunk] = Field(default_factory=list)
    docs_relevant: bool = False
    answer: str = ""
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
