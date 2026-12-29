from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.graph import AgentLLM, GeminiLLM, RetrieverProtocol, build_graph, run_agent
from app.ingest import FastEmbedder, ingest_runbooks
from app.retrieval import EmbedderProtocol, FlashRankReranker, RerankerProtocol, Retriever
from app.schemas import (
    AskRequest,
    AskResponse,
    ExternalServiceError,
    HealthResponse,
    IngestResponse,
    RetrievedChunk,
)
from app.telemetry import init_telemetry, set_span_attributes, traced_span

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """Application-scoped dependencies reused across requests."""

    settings: Settings
    qdrant_client: Any | None = None
    embedder: EmbedderProtocol | None = None
    reranker: RerankerProtocol | None = None
    retriever: RetrieverProtocol | None = None
    llm: AgentLLM | None = None
    graph: Any | None = None

    def get_qdrant_client(self) -> Any:
        if self.qdrant_client is None:
            self.qdrant_client = QdrantClient(url=self.settings.qdrant_url)
        return self.qdrant_client

    def get_embedder(self) -> EmbedderProtocol:
        if self.embedder is None:
            try:
                self.embedder = FastEmbedder(
                    dense_model=self.settings.dense_model,
                    sparse_model=self.settings.sparse_model,
                )
            except Exception as exc:
                raise ExternalServiceError(
                    f"Failed to load FastEmbed models: {type(exc).__name__}"
                ) from exc
        return self.embedder

    def get_reranker(self) -> RerankerProtocol:
        if self.reranker is None:
            self.reranker = FlashRankReranker(model_name=self.settings.rerank_model)
        return self.reranker

    def get_retriever(self) -> RetrieverProtocol:
        if self.retriever is None:
            self.retriever = Retriever(
                settings=self.settings,
                client=self.get_qdrant_client(),
                embedder=self.get_embedder(),
                reranker=self.get_reranker(),
            )
        return self.retriever

    def get_llm(self) -> AgentLLM:
        if self.llm is None:
            self.llm = GeminiLLM(settings=self.settings)
        return self.llm

    def get_graph(self) -> Any:
        if self.graph is None:
            self.graph = build_graph(
                retriever=self.get_retriever(),
                llm=self.get_llm(),
                model_name=self.settings.gemini_model,
            )
        return self.graph

    def warm_up(self) -> None:
        """Pre-initialize heavy local models and graph once at startup."""
        try:
            embedder = self.get_embedder()
            embedder.embed_dense(["warmup"])
            embedder.embed_sparse(["warmup"])
        except Exception as exc:
            logger.warning("Startup embedder warm-up skipped: %s", type(exc).__name__)

        try:
            reranker = self.get_reranker()
            reranker.rerank(
                "warmup",
                [RetrievedChunk(source="warmup", section="warmup", text="warmup", score=0.0)],
                top_k=1,
            )
        except Exception as exc:
            logger.warning("Startup reranker warm-up skipped: %s", type(exc).__name__)

        try:
            self.get_graph()
        except Exception as exc:
            logger.warning("Startup graph warm-up skipped: %s", type(exc).__name__)


def create_app(
    settings: Settings | None = None,
    qdrant_client: Any | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    retriever: RetrieverProtocol | None = None,
    llm: AgentLLM | None = None,
    enable_telemetry: bool = True,
    warm_up: bool = False,
) -> FastAPI:
    """Create and configure the KubeGuide FastAPI application."""
    resolved_settings = settings or get_settings()
    container = AppContainer(
        settings=resolved_settings,
        qdrant_client=qdrant_client,
        embedder=embedder,
        reranker=reranker,
        retriever=retriever,
        llm=llm,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if enable_telemetry:
            init_telemetry(resolved_settings)
        fastapi_app.state.container = container
        if warm_up:
            container.warm_up()
        yield

    application = FastAPI(title="KubeGuide", version="0.1.0", lifespan=lifespan)

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse | JSONResponse:
        app_container: AppContainer = request.app.state.container
        try:
            app_container.get_qdrant_client().get_collections()
        except Exception:
            return JSONResponse(
                status_code=503,
                content=HealthResponse(status="degraded", qdrant="error").model_dump(),
            )
        return HealthResponse(status="ok", qdrant="ok")

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(request: Request) -> IngestResponse:
        app_container: AppContainer = request.app.state.container
        try:
            return ingest_runbooks(
                settings=app_container.settings,
                client=app_container.get_qdrant_client(),
                embedder=app_container.get_embedder(),
            )
        except ExternalServiceError as exc:
            raise HTTPException(status_code=503, detail=f"External service error: {exc}") from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"External service error during ingestion: {type(exc).__name__}",
            ) from exc

    @application.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        app_container: AppContainer = request.app.state.container
        start = time.perf_counter()
        score_type = (
            "cosine" if payload.mode == "dense_only" else "flashrank_cross_encoder"
        )
        with traced_span(
            "ask_request",
            {
                "kubeguide.retrieval.mode": payload.mode,
                "kubeguide.retrieval.score_type": score_type,
                "kubeguide.llm.model": app_container.settings.gemini_model,
            },
        ) as span:
            try:
                final_state = run_agent(
                    compiled_graph=app_container.get_graph(),
                    question=payload.question,
                    mode=payload.mode,
                )
            except ExternalServiceError as exc:
                set_span_attributes(span, {"kubeguide.error": type(exc).__name__})
                raise HTTPException(
                    status_code=503,
                    detail=f"External service error: {exc}",
                ) from exc
            except Exception as exc:
                set_span_attributes(span, {"kubeguide.error": type(exc).__name__})
                raise HTTPException(
                    status_code=503,
                    detail=f"External service error during query: {type(exc).__name__}",
                ) from exc

            latency_ms = int((time.perf_counter() - start) * 1000)
            set_span_attributes(
                span,
                {
                    "kubeguide.retrieval.doc_count": len(final_state.retrieved_docs),
                    "kubeguide.retrieval.sources": [
                        d.source for d in final_state.retrieved_docs
                    ],
                    "kubeguide.retrieval.scores": [
                        round(float(d.score), 4) for d in final_state.retrieved_docs
                    ],
                    "kubeguide.agent.route": final_state.route,
                    "kubeguide.agent.rewrite_attempts": final_state.rewrite_attempts,
                    "kubeguide.agent.abstained": final_state.abstained,
                    "kubeguide.citation.count": len(final_state.citations),
                    "kubeguide.latency_ms": latency_ms,
                },
            )
            return AskResponse(
                answer=final_state.answer,
                abstained=final_state.abstained,
                rewritten_query=final_state.rewritten_query,
                citations=final_state.citations,
                latency_ms=latency_ms,
            )

    return application


app = create_app(warm_up=True)
