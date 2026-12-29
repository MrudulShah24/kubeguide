from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import uuid

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.schemas import ChunkMetadata, DocumentChunk, IngestResponse

SUPPORTED_EXTENSIONS = {".md", ".txt"}
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_SIZE = 384


@dataclass(frozen=True)
class _Section:
    heading: str
    heading_line: str
    body: str


def _parse_fence_opener(line: str) -> tuple[str, int] | None:
    stripped = line.lstrip()
    for ch in ("`", "~"):
        if stripped.startswith(ch * 3):
            count = len(stripped) - len(stripped.lstrip(ch))
            return ch, count
    return None


def _is_fence_closer(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.strip()
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def _split_into_sections(content: str, default_section: str = "General") -> list[_Section]:
    """Split markdown/text into heading-scoped sections, ignoring # inside code fences."""
    lines = content.splitlines()
    sections: list[_Section] = []

    current_heading = default_section
    current_heading_line = ""
    buffer: list[str] = []
    fence: tuple[str, int] | None = None

    for line in lines:
        if fence is not None:
            buffer.append(line)
            if _is_fence_closer(line, fence[0], fence[1]):
                fence = None
            continue

        opener = _parse_fence_opener(line)
        if opener is not None:
            fence = opener
            buffer.append(line)
            continue

        stripped = line.strip()
        if stripped.startswith("#"):
            hashes, _, rest = stripped.partition(" ")
            if hashes and set(hashes) == {"#"} and len(hashes) <= 6 and rest.strip():
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(
                        _Section(
                            heading=current_heading,
                            heading_line=current_heading_line,
                            body=body,
                        )
                    )
                current_heading = rest.strip().rstrip("#").strip()
                current_heading_line = f"{hashes} {current_heading}"
                buffer = []
                continue

        buffer.append(line)

    trailing_body = "\n".join(buffer).strip()
    if trailing_body:
        sections.append(
            _Section(
                heading=current_heading,
                heading_line=current_heading_line,
                body=trailing_body,
            )
        )

    return sections


def _split_section_into_blocks(body: str) -> list[tuple[str, bool]]:
    """Split section body into atomic blocks: (text, is_code_block)."""
    lines = body.splitlines()
    blocks: list[tuple[str, bool]] = []
    prose_buf: list[str] = []
    code_buf: list[str] = []
    fence: tuple[str, int] | None = None

    def flush_prose() -> None:
        text = "\n".join(prose_buf).strip()
        if text:
            blocks.append((text, False))
        prose_buf.clear()

    for line in lines:
        if fence is not None:
            code_buf.append(line)
            if _is_fence_closer(line, fence[0], fence[1]):
                blocks.append(("\n".join(code_buf).strip(), True))
                code_buf.clear()
                fence = None
            continue

        opener = _parse_fence_opener(line)
        if opener is not None:
            flush_prose()
            fence = opener
            code_buf.append(line)
            continue

        if not line.strip():
            flush_prose()
        else:
            prose_buf.append(line)

    if code_buf:
        blocks.append(("\n".join(code_buf).strip(), True))
    flush_prose()
    return blocks


def _split_oversized_prose(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized prose paragraph on word boundaries."""
    if len(text) <= max_chars:
        return [text]

    words = text.split()
    if not words:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > max_chars:
            part = " ".join(current)
            parts.append(part)
            if overlap > 0:
                overlap_words: list[str] = []
                overlap_len = 0
                for prev_word in reversed(current):
                    step = len(prev_word) + (1 if overlap_words else 0)
                    if overlap_len + step > overlap:
                        break
                    overlap_words.insert(0, prev_word)
                    overlap_len += step
                current = overlap_words
                current_len = overlap_len
            else:
                current = []
                current_len = 0

        current.append(word)
        current_len += len(word) + (1 if len(current) > 1 else 0)

    if current:
        parts.append(" ".join(current))
    return parts


def _pack_section_blocks(
    section: _Section,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Pack blocks within a section up to chunk_size without splitting code fences."""
    blocks = _split_section_into_blocks(section.body)
    if not blocks:
        return []

    prefix = f"{section.heading_line}\n\n" if section.heading_line else ""
    effective_limit = max(chunk_size - len(prefix), 120)

    expanded_blocks: list[tuple[str, bool]] = []
    for block_text, is_code in blocks:
        if is_code or len(block_text) <= effective_limit:
            expanded_blocks.append((block_text, is_code))
        else:
            for piece in _split_oversized_prose(block_text, effective_limit, chunk_overlap):
                expanded_blocks.append((piece, False))

    packed: list[str] = []
    current_blocks: list[str] = []
    current_len = 0

    for block_text, _is_code in expanded_blocks:
        sep_len = 2 if current_blocks else 0
        candidate_len = len(prefix) + current_len + sep_len + len(block_text)

        if current_blocks and candidate_len > chunk_size:
            packed.append(prefix + "\n\n".join(current_blocks))
            current_blocks = [block_text]
            current_len = len(block_text)
        else:
            current_blocks.append(block_text)
            current_len += sep_len + len(block_text)

    if current_blocks:
        packed.append(prefix + "\n\n".join(current_blocks))

    return packed


def make_chunk_id(source: str, chunk_index: int) -> str:
    """Create a deterministic UUID for idempotent Qdrant upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source}:{chunk_index}"))


def chunk_markdown(
    content: str,
    source: str,
    chunk_size: int = 800,
    chunk_overlap: int = 0,
) -> list[DocumentChunk]:
    """Chunk a markdown or text runbook preserving headings and CLI code blocks."""
    source_name = Path(source).name
    sections = _split_into_sections(content)

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section in sections:
        texts = _pack_section_blocks(
            section=section,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in texts:
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks.append(
                DocumentChunk(
                    id=make_chunk_id(source_name, chunk_index),
                    text=text,
                    metadata=ChunkMetadata(
                        source=source_name,
                        section=section.heading,
                        chunk_index=chunk_index,
                        content_hash=content_hash,
                    ),
                )
            )
            chunk_index += 1

    return chunks


def load_runbook_chunks(
    runbooks_dir: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 0,
) -> tuple[list[Path], list[DocumentChunk]]:
    """Read supported .md/.txt runbooks and produce heading-aware chunks."""
    if not runbooks_dir.exists():
        return [], []

    files = sorted(
        p
        for p in runbooks_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    all_chunks: list[DocumentChunk] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        all_chunks.extend(
            chunk_markdown(
                content=content,
                source=file_path.name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return files, all_chunks


class FastEmbedder:
    """Thin adapter around fastembed dense + sparse BM25 models."""

    def __init__(
        self,
        dense_model: str,
        sparse_model: str,
        cache_dir: str | None = None,
    ) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        resolved_cache = cache_dir or str(Path.home() / ".cache" / "fastembed")
        Path(resolved_cache).mkdir(parents=True, exist_ok=True)
        self._dense = TextEmbedding(model_name=dense_model, cache_dir=resolved_cache)
        self._sparse = SparseTextEmbedding(model_name=sparse_model, cache_dir=resolved_cache)

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._dense.embed(texts)]

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        vectors: list[models.SparseVector] = []
        for sparse in self._sparse.embed(texts):
            vectors.append(
                models.SparseVector(
                    indices=sparse.indices.tolist(),
                    values=sparse.values.tolist(),
                )
            )
        return vectors


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int = DENSE_VECTOR_SIZE,
) -> None:
    """Idempotently ensure the Qdrant collection exists with dense + sparse BM25 config."""
    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )


def ingest_runbooks(
    settings: Settings,
    client: QdrantClient | None = None,
    embedder: FastEmbedder | None = None,
) -> IngestResponse:
    """Chunk runbooks and idempotently upsert dense + sparse vectors into Qdrant."""
    files, chunks = load_runbook_chunks(
        runbooks_dir=settings.runbooks_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not files:
        return IngestResponse(files_indexed=0, chunks_upserted=0)

    qdrant = client or QdrantClient(url=settings.qdrant_url)
    vec_embedder = embedder or FastEmbedder(
        dense_model=settings.dense_model,
        sparse_model=settings.sparse_model,
    )

    texts = [chunk.text for chunk in chunks]
    dense_vectors = vec_embedder.embed_dense(texts)
    sparse_vectors = vec_embedder.embed_sparse(texts)

    points = [
        models.PointStruct(
            id=chunk.id,
            vector={
                DENSE_VECTOR_NAME: dense_vec,
                SPARSE_VECTOR_NAME: sparse_vec,
            },
            payload={
                "text": chunk.text,
                "source": chunk.metadata.source,
                "section": chunk.metadata.section,
                "chunk_index": chunk.metadata.chunk_index,
                "content_hash": chunk.metadata.content_hash,
            },
        )
        for chunk, dense_vec, sparse_vec in zip(
            chunks, dense_vectors, sparse_vectors, strict=True
        )
    ]

    ensure_collection(qdrant, settings.qdrant_collection)
    qdrant.upsert(collection_name=settings.qdrant_collection, points=points)

    ids_by_source: dict[str, list[str]] = {}
    for chunk in chunks:
        ids_by_source.setdefault(chunk.metadata.source, []).append(chunk.id)

    for source_name, active_ids in sorted(ids_by_source.items()):
        qdrant.delete(
            collection_name=settings.qdrant_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source_name),
                        )
                    ],
                    must_not=[
                        models.HasIdCondition(has_id=active_ids),
                    ],
                )
            ),
        )

    return IngestResponse(files_indexed=len(files), chunks_upserted=len(points))
