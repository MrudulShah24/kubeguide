from __future__ import annotations

import html
import os
import re
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
PHOENIX_UI_URL = os.getenv("PHOENIX_UI_URL", "http://localhost:6006").rstrip("/")

MODE_LABELS = {
    "Hybrid + Rerank": "hybrid_rerank",
    "Dense Only": "dense_only",
}

MODE_DESCRIPTIONS = {
    "hybrid_rerank": (
        "Combines semantic and BM25 search via RRF, then reranks with FlashRank."
    ),
    "dense_only": (
        "Runs single-stage cosine similarity search over dense embeddings."
    ),
}

EXAMPLE_QUESTIONS = [
    "Why is my Kubernetes pod in CrashLoopBackOff?",
    "What does exit code 137 mean?",
    "Why is my Lambda function timing out?",
    "Why is my EC2 instance running slowly?",
    "Why does S3 return AccessDenied?",
    "Why is my Kubernetes pod stuck in Pending?",
]


def format_score_label(mode: str) -> str:
    """Return a mode-accurate retrieval score label."""
    if mode == "dense_only":
        return "Cosine Similarity"
    return "FlashRank Score"


def format_response_time(latency_ms: int | float) -> str:
    """Format millisecond latency in seconds rounded to two decimal places."""
    seconds = max(0.0, float(latency_ms)) / 1000.0
    return f"{seconds:.2f} s"


_CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")


def format_answer_markdown(answer: str) -> str:
    """Escape unescaped dollar signs outside code blocks so shell variables render literally."""
    parts = _CODE_SPAN_RE.split(answer)
    for idx in range(0, len(parts), 2):
        parts[idx] = re.sub(r"(?<!\\)\$", r"\\$", parts[idx])
    return "".join(parts)


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            return str(payload["detail"])
    except Exception:
        pass
    return f"HTTP {response.status_code}"


def check_backend_health(base_url: str = API_BASE_URL) -> tuple[bool, str]:
    """Query GET /health over HTTP without raising."""
    try:
        resp = httpx.get(f"{base_url}/health", timeout=4.0)
        data = resp.json()
        if resp.status_code == 200 and data.get("status") == "ok":
            return True, f"Online (Qdrant: {data.get('qdrant', 'ok')})"
        return False, f"Degraded (Qdrant: {data.get('qdrant', 'error')})"
    except httpx.TimeoutException:
        return False, "Health check timed out"
    except httpx.ConnectError:
        return False, "Backend unreachable"
    except Exception:
        return False, "Backend health error"


def trigger_ingest(base_url: str = API_BASE_URL) -> tuple[bool, str]:
    """Call POST /ingest over HTTP."""
    try:
        resp = httpx.post(f"{base_url}/ingest", timeout=120.0)
        if resp.status_code != 200:
            return False, f"Ingestion failed: {_extract_error_detail(resp)}"
        data = resp.json()
        files_indexed = int(data["files_indexed"])
        chunks_upserted = int(data["chunks_upserted"])
        return True, f"Indexed {files_indexed} files ({chunks_upserted} chunks)."
    except httpx.TimeoutException:
        return False, "Ingestion timed out while embedding runbooks."
    except httpx.ConnectError:
        return False, "Backend unavailable during ingestion."
    except (ValueError, KeyError, TypeError):
        return False, "Received an invalid response from /ingest."
    except httpx.HTTPError as exc:
        return False, f"Ingestion request error: {type(exc).__name__}"


def ask_question(
    question: str,
    mode: str,
    base_url: str = API_BASE_URL,
) -> tuple[dict[str, Any] | None, str | None]:
    """Call POST /ask over HTTP."""
    try:
        resp = httpx.post(
            f"{base_url}/ask",
            json={"question": question, "mode": mode},
            timeout=60.0,
        )
        if resp.status_code != 200:
            return None, _extract_error_detail(resp)
        data = resp.json()
        required = {"answer", "abstained", "citations", "latency_ms"}
        if not isinstance(data, dict) or not required.issubset(data.keys()):
            return None, "Received an incomplete response from the API."
        return data, None
    except httpx.TimeoutException:
        return None, "Request timed out waiting for the backend."
    except httpx.ConnectError:
        return None, "Backend is unavailable. Verify the API service is running."
    except ValueError:
        return None, "Backend returned invalid JSON."
    except httpx.HTTPError as exc:
        return None, f"HTTP request failed: {type(exc).__name__}"


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #132238 0%, #0B1220 55%);
            color: #E2E8F0;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1080px;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }
        [data-testid="stSidebar"] hr {
            margin: 0.75rem 0;
            border-color: #1E293B;
        }
        .kg-sidebar-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .kg-sidebar-sub {
            color: #38BDF8;
            font-size: 0.8rem;
            margin-top: 0.15rem;
            margin-bottom: 0.65rem;
        }
        .kg-hero {
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #111C33 0%, #0F2434 100%);
            border: 1px solid #1E3A5F;
            margin-bottom: 1.35rem;
        }
        .kg-title {
            font-size: 2.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.15;
        }
        .kg-subtitle {
            color: #38BDF8;
            font-size: 0.96rem;
            font-weight: 600;
            margin-top: 0.25rem;
            margin-bottom: 0.6rem;
        }
        .kg-desc {
            color: #CBD5E1;
            font-size: 0.98rem;
            margin: 0;
            line-height: 1.55;
        }
        [data-testid="stForm"] {
            background-color: #0F172A;
            border: 1px solid #1E3A5F;
            border-radius: 14px;
            padding: 1rem 1.15rem 0.9rem 1.15rem;
            margin-bottom: 1rem;
        }
        [data-testid="stTextInput"] input {
            background-color: #0B1220;
            border: 1px solid #334155;
            border-radius: 10px;
            color: #F8FAFC;
            font-size: 1rem;
            padding: 0.6rem 0.85rem;
        }
        [data-testid="stTextInput"] input:focus {
            border-color: #38BDF8;
            box-shadow: 0 0 0 1px #38BDF8;
        }
        .stButton button, [data-testid="stFormSubmitButton"] button {
            white-space: normal;
            height: auto;
            min-height: 2.6rem;
            line-height: 1.3;
            padding: 0.45rem 0.85rem;
        }
        .kg-meta-row {
            margin-top: 0.35rem;
            margin-bottom: 0.85rem;
        }
        .kg-meta-pill {
            display: inline-block;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            background-color: #132A3E;
            border: 1px solid #1E4E68;
            color: #7DD3FC;
            font-size: 0.82rem;
            font-weight: 500;
            margin-right: 0.5rem;
            margin-bottom: 0.35rem;
        }
        .kg-answer-card {
            background-color: #0F172A;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            line-height: 1.68;
            color: #E2E8F0;
            margin-bottom: 1rem;
        }
        .kg-abstain {
            background-color: #1E1B2E;
            border: 1px solid #F59E0B;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            color: #FDE68A;
            line-height: 1.6;
            margin-bottom: 1rem;
        }
        .kg-abstain-title {
            font-size: 1rem;
            font-weight: 700;
            color: #FBBF24;
            margin-bottom: 0.35rem;
        }
        .kg-citation {
            background-color: #0F172A;
            border: 1px solid #1E293B;
            border-left: 3px solid #14B8A6;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            line-height: 1.5;
        }
        .kg-badge {
            display: inline-block;
            padding: 0.22rem 0.6rem;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .kg-badge-ok {
            background-color: #0F2E2B;
            color: #2DD4BF;
            border: 1px solid #14B8A6;
        }
        .kg-badge-err {
            background-color: #2D161E;
            color: #FDA4AF;
            border: 1px solid #F43F5E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _submit_question(question: str, mode: str) -> None:
    cleaned = question.strip()
    if not cleaned:
        st.session_state["last_error"] = "Please enter a troubleshooting question before submitting."
        return

    st.session_state["last_error"] = None
    with st.spinner("Searching runbooks and preparing your answer..."):
        data, error = ask_question(cleaned, mode=mode)

    if error is not None:
        st.session_state["last_error"] = error
        st.session_state["last_response"] = None
    else:
        st.session_state["last_response"] = data
        st.session_state["last_mode"] = mode
        st.session_state["last_question"] = cleaned


def render_app() -> None:
    st.set_page_config(
        page_title="KubeGuide — Enterprise Knowledge Agent",
        layout="wide",
    )
    _inject_styles()

    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("last_response", None)
    st.session_state.setdefault("last_mode", "hybrid_rerank")
    st.session_state.setdefault("last_question", "")
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("ingest_status", None)

    if st.session_state.pop("_clear_input", False):
        st.session_state["question_input"] = ""

    with st.sidebar:
        st.markdown(
            '<div class="kg-sidebar-title">KubeGuide</div>'
            '<div class="kg-sidebar-sub">Enterprise Knowledge Agent</div>',
            unsafe_allow_html=True,
        )

        healthy, health_msg = check_backend_health()
        badge_cls = "kg-badge-ok" if healthy else "kg-badge-err"
        st.markdown(
            f'<span class="kg-badge {badge_cls}">{html.escape(health_msg)}</span>',
            unsafe_allow_html=True,
        )

        st.divider()
        selected_label = st.radio(
            "Retrieval Mode",
            options=list(MODE_LABELS.keys()),
            index=0,
        )
        selected_mode = MODE_LABELS[selected_label]
        st.caption(MODE_DESCRIPTIONS[selected_mode])

        st.divider()
        if st.button("Ingest / Re-index Runbooks", use_container_width=True):
            with st.spinner("Indexing runbooks into Qdrant..."):
                ok, msg = trigger_ingest()
            st.session_state["ingest_status"] = (ok, msg)

        if st.session_state["ingest_status"] is not None:
            ok, msg = st.session_state["ingest_status"]
            if ok:
                st.success(msg)
            else:
                st.error(msg)

        st.link_button(
            "Open Arize Phoenix Dashboard",
            PHOENIX_UI_URL,
            use_container_width=True,
        )

    st.markdown(
        """
        <div class="kg-hero">
            <div class="kg-title">KubeGuide</div>
            <div class="kg-subtitle">Self-Evaluating Enterprise Knowledge Agent</div>
            <p class="kg-desc">
                Troubleshoot Kubernetes and AWS issues using verified runbooks,
                intelligent retrieval and evidence-backed AI answers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("ask_form", clear_on_submit=False):
        question_val = st.text_input(
            "Ask a Kubernetes or AWS troubleshooting question",
            key="question_input",
            placeholder="e.g., What does exit code 137 mean in Kubernetes?",
        )
        col_submit, col_clear, _ = st.columns([3.2, 1.8, 5.0])
        with col_submit:
            submitted = st.form_submit_button("Ask KubeGuide", type="primary", use_container_width=True)
        with col_clear:
            cleared = st.form_submit_button("Clear", use_container_width=True)

    if cleared:
        st.session_state["last_response"] = None
        st.session_state["last_error"] = None
        st.session_state["last_question"] = ""
        st.session_state["_clear_input"] = True
        st.rerun()

    if submitted:
        _submit_question(question_val, selected_mode)

    if st.session_state["last_response"] is None and st.session_state["last_error"] is None:
        st.markdown("#### Example Questions")
        cols = st.columns(2, gap="medium")
        for idx, example in enumerate(EXAMPLE_QUESTIONS):
            with cols[idx % 2]:
                if st.button(example, key=f"example_{idx}", use_container_width=True):
                    _submit_question(example, selected_mode)
                    st.rerun()

    if st.session_state["last_error"] is not None:
        st.error(st.session_state["last_error"])

    response = st.session_state["last_response"]
    if response is not None:
        used_mode = st.session_state["last_mode"]
        mode_display = next(
            (label for label, val in MODE_LABELS.items() if val == used_mode),
            used_mode,
        )
        rewritten = response.get("rewritten_query")
        response_time_text = format_response_time(response.get("latency_ms", 0))

        meta_html = (
            '<div class="kg-meta-row">'
            f'<span class="kg-meta-pill">Mode: {html.escape(mode_display)}</span>'
            f'<span class="kg-meta-pill">Response time: {html.escape(response_time_text)}</span>'
        )
        if rewritten:
            meta_html += (
                f'<span class="kg-meta-pill">Rewritten Query: {html.escape(str(rewritten))}</span>'
            )
        meta_html += "</div>"
        st.markdown(meta_html, unsafe_allow_html=True)

        if response.get("abstained"):
            st.markdown(
                (
                    '<div class="kg-abstain">'
                    '<div class="kg-abstain-title">Insufficient Evidence</div>'
                    f'{html.escape(str(response["answer"]))}'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown("#### Answer")
            with st.container(border=True):
                st.markdown(format_answer_markdown(str(response["answer"])))

        citations = response.get("citations") or []
        if citations:
            score_label = format_score_label(used_mode)
            with st.expander(f"Supporting Citations ({len(citations)})", expanded=True):
                for citation in citations:
                    st.markdown(
                        (
                            '<div class="kg-citation">'
                            f'<strong>{html.escape(str(citation["source"]))}</strong> — '
                            f'{html.escape(str(citation["section"]))}<br/>'
                            f'<span style="color:#94A3B8;font-size:0.85rem;">'
                            f'{html.escape(score_label)}: {float(citation["score"]):.4f}'
                            "</span></div>"
                        ),
                        unsafe_allow_html=True,
                    )
        elif not response.get("abstained"):
            st.caption("No runbook citations attached (direct greeting or meta reply).")


if __name__ == "__main__":
    render_app()
