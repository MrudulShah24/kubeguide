from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingest import chunk_markdown, ingest_runbooks, load_runbook_chunks


class FakeEmbedder:
    """Deterministic lightweight embedder for unit tests (no model downloads)."""

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[float(i + 1)] + [0.0] * 383 for i, _ in enumerate(texts)]

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=[1, 2], values=[1.0, 0.5])
            for _ in texts
        ]


def test_chunk_markdown_preserves_source_and_section_metadata() -> None:
    md = (
        "# Kubernetes — OOMKilled\n\n"
        "## Exit Code 137\n\n"
        "Exit 137 reflects SIGKILL.\n\n"
        "## Remediate and verify\n\n"
        "Reduce batch size.\n"
    )
    chunks = chunk_markdown(md, source="/tmp/runbooks/oomkilled.md", chunk_size=800)

    assert len(chunks) == 2
    assert chunks[0].metadata.source == "oomkilled.md"
    assert chunks[0].metadata.section == "Exit Code 137"
    assert chunks[0].metadata.chunk_index == 0

    assert chunks[1].metadata.source == "oomkilled.md"
    assert chunks[1].metadata.section == "Remediate and verify"
    assert chunks[1].metadata.chunk_index == 1


def test_chunk_markdown_ignores_hash_comments_inside_code_blocks() -> None:
    md = (
        "# AWS EC2\n\n"
        "## Check instance\n\n"
        "Run diagnostics:\n\n"
        "```bash\n"
        "# This comment must not become a heading\n"
        "aws sts get-caller-identity\n"
        "```\n"
    )
    chunks = chunk_markdown(md, source="aws-ec2-connectivity.md", chunk_size=800)

    assert len(chunks) == 1
    assert chunks[0].metadata.section == "Check instance"
    assert "# This comment must not become a heading" in chunks[0].text


def test_chunk_markdown_does_not_split_cli_code_blocks() -> None:
    code_block = (
        "```bash\n"
        "NS=payments\n"
        "POD=api-7c9df86d44-kt8jg\n"
        "kubectl describe pod \"$POD\" -n \"$NS\"\n"
        "kubectl logs \"$POD\" -n \"$NS\" --previous --tail=100\n"
        "kubectl logs \"$POD\" -n \"$NS\" --tail=50\n"
        "```"
    )
    md = (
        "## Capture logs\n\n"
        + ("Intro sentence describing the incident context. " * 6).strip()
        + "\n\n"
        + code_block
        + "\n\n"
        + ("Follow-up verification step after running the commands. " * 6).strip()
    )
    chunks = chunk_markdown(md, source="crashloopbackoff.md", chunk_size=350)

    assert len(chunks) >= 3
    code_chunks = [c for c in chunks if "kubectl describe pod" in c.text]
    assert len(code_chunks) == 1
    assert code_block in code_chunks[0].text
    assert all(c.metadata.section == "Capture logs" for c in chunks)


def test_load_runbook_chunks_filters_supported_extensions(tmp_path: Path) -> None:
    (tmp_path / "valid.md").write_text("## Section A\n\nMarkdown body.\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Plain text troubleshooting note.\n", encoding="utf-8")
    (tmp_path / "ignore.pdf").write_bytes(b"%PDF-1.4 fake")

    files, chunks = load_runbook_chunks(tmp_path)

    assert [f.name for f in files] == ["notes.txt", "valid.md"]
    assert {c.metadata.source for c in chunks} == {"notes.txt", "valid.md"}


def test_ingest_runbooks_is_idempotent_across_repeated_runs(tmp_path: Path) -> None:
    runbook = tmp_path / "crashloopbackoff.md"
    runbook.write_text(
        "# K8s\n\n## Exit Code 137\n\nCheck OOMKilled.\n\n## Verify\n\nCheck rollout.\n",
        encoding="utf-8",
    )

    settings = Settings(
        runbooks_dir=tmp_path,
        qdrant_collection="test_runbooks",
        chunk_size=800,
    )
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()

    first = ingest_runbooks(settings=settings, client=client, embedder=embedder)
    second = ingest_runbooks(settings=settings, client=client, embedder=embedder)

    assert first.files_indexed == 1
    assert second.files_indexed == 1
    assert first.chunks_upserted == second.chunks_upserted == 2

    count_result = client.count(collection_name="test_runbooks", exact=True)
    assert count_result.count == 2

    # Shrink the runbook to 1 section and verify stale chunks are removed
    runbook.write_text("# K8s\n\n## Exit Code 137\n\nSingle section now.\n", encoding="utf-8")
    third = ingest_runbooks(settings=settings, client=client, embedder=embedder)
    assert third.chunks_upserted == 1
    assert client.count(collection_name="test_runbooks", exact=True).count == 1


class FailingSparseEmbedder(FakeEmbedder):
    """Simulates a sparse embedding failure after dense embeddings succeed."""

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        raise RuntimeError("sparse embedding failure")


def test_ingest_preserves_existing_data_when_embedding_fails(tmp_path: Path) -> None:
    runbook = tmp_path / "crashloopbackoff.md"
    runbook.write_text(
        "# K8s\n\n## Exit Code 137\n\nCheck OOMKilled.\n\n## Verify\n\nCheck rollout.\n",
        encoding="utf-8",
    )

    settings = Settings(
        runbooks_dir=tmp_path,
        qdrant_collection="test_runbooks",
        chunk_size=800,
    )
    client = QdrantClient(":memory:")

    initial = ingest_runbooks(settings=settings, client=client, embedder=FakeEmbedder())
    assert initial.chunks_upserted == 2

    runbook.write_text("# K8s\n\n## Updated\n\nModified runbook.\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sparse embedding failure"):
        ingest_runbooks(settings=settings, client=client, embedder=FailingSparseEmbedder())

    assert client.count(collection_name="test_runbooks", exact=True).count == 2
    records, _ = client.scroll(collection_name="test_runbooks", limit=10)
    assert {r.payload["section"] for r in records} == {"Exit Code 137", "Verify"}


def test_curated_runbooks_chunk_cleanly() -> None:
    runbooks_dir = Path("data/runbooks")
    files, chunks = load_runbook_chunks(runbooks_dir, chunk_size=800, chunk_overlap=0)

    assert len(files) == 12
    assert len(chunks) == 52
    for chunk in chunks:
        assert chunk.metadata.source.endswith(".md")
        assert chunk.metadata.section
        assert len(chunk.text) <= 800
        assert chunk.text.count("```") % 2 == 0
