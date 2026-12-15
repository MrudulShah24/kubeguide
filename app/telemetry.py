from __future__ import annotations

from contextlib import contextmanager
import logging
import threading
import time
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode

from app.config import Settings

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_initialized = False


class _SafeSpanProcessor(SpanProcessor):
    """Wraps an inner SpanProcessor so export failures never disrupt app traffic."""

    def __init__(self, inner: SpanProcessor) -> None:
        self._inner = inner

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        try:
            self._inner.on_start(span, parent_context)
        except Exception:
            logger.debug("Telemetry on_start ignored", exc_info=True)

    def on_end(self, span: ReadableSpan) -> None:
        try:
            self._inner.on_end(span)
        except Exception:
            logger.warning("Telemetry span export failed; continuing request", exc_info=True)

    def shutdown(self) -> None:
        try:
            self._inner.shutdown()
        except Exception:
            logger.debug("Telemetry shutdown ignored", exc_info=True)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        try:
            return self._inner.force_flush(timeout_millis)
        except Exception:
            logger.debug("Telemetry force_flush ignored", exc_info=True)
            return False


def init_telemetry(
    settings: Settings,
    span_exporter: SpanExporter | None = None,
    force_reset: bool = False,
) -> bool:
    """Idempotently configure OpenTelemetry tracing targeting Arize Phoenix."""
    global _initialized
    with _init_lock:
        if _initialized and not force_reset:
            return False

        try:
            resource = Resource.create(
                {
                    "service.name": "kubeguide-api",
                    "openinference.project.name": "kubeguide",
                }
            )
            provider = TracerProvider(resource=resource)
            if span_exporter is not None:
                processor: SpanProcessor = _SafeSpanProcessor(SimpleSpanProcessor(span_exporter))
            else:
                exporter = OTLPSpanExporter(
                    endpoint=settings.phoenix_collector_endpoint,
                    insecure=True,
                )
                processor = _SafeSpanProcessor(BatchSpanProcessor(exporter))
            provider.add_span_processor(processor)

            # Force reset cleanly in tests even when an earlier TracerProvider was registered
            if force_reset:
                trace._TRACER_PROVIDER_SET_ONCE._done = False  # noqa: SLF001
            trace.set_tracer_provider(provider)
            _initialized = True
            return True
        except Exception:
            logger.warning("Failed to initialize OpenTelemetry; continuing without tracing", exc_info=True)
            return False


def get_tracer(name: str = "kubeguide") -> trace.Tracer:
    """Return the configured OpenTelemetry tracer."""
    return trace.get_tracer(name)


def set_span_attributes(span: Span, attributes: dict[str, Any]) -> None:
    """Safely attach non-empty primitive/sequence attributes to a span."""
    try:
        for key, value in attributes.items():
            if value is None:
                continue
            span.set_attribute(key, value)
    except Exception:
        logger.debug("Ignoring telemetry attribute error", exc_info=True)


def record_llm_usage(response: Any, model_name: str) -> None:
    """Record Gemini model name and token usage onto the currently active span."""
    try:
        span = trace.get_current_span()
        attrs: dict[str, Any] = {"kubeguide.llm.model": model_name}
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_token_count", None)
            completion_tokens = getattr(usage, "candidates_token_count", None)
            total_tokens = getattr(usage, "total_token_count", None)
            if prompt_tokens is not None:
                attrs["llm.token_count.prompt"] = int(prompt_tokens)
            if completion_tokens is not None:
                attrs["llm.token_count.completion"] = int(completion_tokens)
            if total_tokens is not None:
                attrs["llm.token_count.total"] = int(total_tokens)
        set_span_attributes(span, attrs)
    except Exception:
        logger.debug("Ignoring LLM usage telemetry error", exc_info=True)


@contextmanager
def traced_span(
    name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """Context manager creating a child span with duration and error status."""
    tracer = get_tracer()
    start = time.perf_counter()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            set_span_attributes(span, attributes)
        try:
            yield span
        except Exception as exc:
            try:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            except Exception:
                pass
            raise
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            set_span_attributes(span, {"kubeguide.duration_ms": duration_ms})
