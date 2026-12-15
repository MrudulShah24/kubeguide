from __future__ import annotations

import ast
from pathlib import Path

from ui.app import format_score_label


FORBIDDEN_UI_IMPORTS = {
    "app",
    "langgraph",
    "qdrant_client",
    "fastembed",
    "flashrank",
    "google",
}


def test_streamlit_ui_has_no_backend_or_retrieval_imports() -> None:
    ui_path = Path("ui/app.py")
    tree = ast.parse(ui_path.read_text(encoding="utf-8"))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(FORBIDDEN_UI_IMPORTS)


def test_score_label_matches_retrieval_mode() -> None:
    assert "FlashRank" in format_score_label("hybrid_rerank")
    assert "Cosine" in format_score_label("dense_only")
