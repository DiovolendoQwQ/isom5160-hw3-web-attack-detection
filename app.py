"""Streamlit web application for ISOM5160 Homework 3: Web-Attack Detection.

Loads the fine-tuned transformer classifier from the author's Hugging Face Hub
repository, accepts HTTP requests, URL paths, query strings, or server log lines,
and returns an actionable classification (Attack Payload vs. Benign Request) with
a percentage confidence score.
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from transformers import pipeline

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

PATCH_VERSION: str = "Patch v1"
STUDENT_ID: str = "21374430"
MODEL_HUB_ID: str = "DIOVOLENDO/isom5160-hw3-web-attack-detection"

MAX_INPUT_CHARS: int = 4000
MAX_TOKEN_LENGTH: int = 384
PREVIEW_CHARS: int = 120

LABEL_DISPLAY: dict[str, dict[str, str]] = {
    "payload": {
        "title": "Web-Attack Payload Detected",
        "severity": "error",
        "guidance": (
            "Flagged as potentially malicious web traffic (e.g., SQL injection, "
            "XSS, path traversal, or command injection). Escalate or inspect "
            "before permitting."
        ),
    },
    "benign": {
        "title": "Benign Request",
        "severity": "success",
        "guidance": (
            "No attack pattern detected in this request. Treat as normal traffic "
            "under standard monitoring."
        ),
    },
}

RAW_LABEL_NORMALIZATION: dict[str, str] = {
    "payload": "payload",
    "label_1": "payload",
    "1": "payload",
    "benign": "benign",
    "label_0": "benign",
    "0": "benign",
}

EXAMPLE_REQUESTS: list[dict[str, str]] = [
    {
        "name": "SQL Injection (Query String)",
        "text": (
            "GET /search?query=456') AND 8379=(SELECT COUNT(*) FROM users) "
            "AND ('a'='a HTTP/1.1"
        ),
    },
    {
        "name": "Cross-Site Scripting (XSS)",
        "text": "GET /comment?msg=<script>alert(document.cookie)</script> HTTP/1.1",
    },
    {
        "name": "Benign HTTP GET Request (Full Log)",
        "text": (
            "GET, Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 "
            "(like Gecko), no-cache, no-cache, text/xml,application/xml,"
            "application/xhtml+xml,text/html;q=0.9,text/plain;q=0.8,image/png,"
            "*/*;q=0.5, x-gzip, x-deflate, gzip, deflate, utf-8, utf-8;q=0.5, "
            "*;q=0.5, en, localhost:8080, "
            "JSESSIONID=2DC98A773414038056508272FAC02B4A, close, "
            "http://localhost:8080/tienda1/publico/carrito.jsp HTTP/1.1"
        ),
    },
    {
        "name": "Benign HTTP Request Line",
        "text": "GET /tienda1/publico/carrito.jsp HTTP/1.1",
    },
]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def print_patch_banner() -> None:
    """Print the clearly labelled patch version identifier to the command window.

    Args:
        None.

    Returns:
        None.
    """
    print(f"[ISOM5160 HW3 Web-Attack Detection] Running {PATCH_VERSION}")


def get_hf_token() -> str | None:
    """Retrieve the Hugging Face access token from Streamlit secrets or environment.

    Never stores or logs any secret token in source code or UI output.

    Args:
        None.

    Returns:
        Token string if configured in Streamlit secrets or ``HF_TOKEN``, else ``None``.
    """
    try:
        secret_token = st.secrets.get("HF_TOKEN")
        if secret_token:
            return str(secret_token)
    except Exception:
        pass
    env_token = os.environ.get("HF_TOKEN")
    return env_token if env_token else None


@st.cache_resource(show_spinner="Loading fine-tuned web-attack detection model...")
def load_classifier(model_source: str) -> Any:
    """Load and cache the fine-tuned text-classification pipeline on CPU.

    Uses the exact Streamlit Community Cloud settings required by the brief:
    ``device="cpu"`` and ``model_kwargs={"low_cpu_mem_usage": False}``.

    Args:
        model_source: Hugging Face Hub repository ID (or local path override).

    Returns:
        Initialised Hugging Face ``TextClassificationPipeline``.
    """
    token = get_hf_token()
    return pipeline(
        "text-classification",
        model=model_source,
        tokenizer=model_source,
        device="cpu",
        token=token,
        model_kwargs={"low_cpu_mem_usage": False},
    )


def sanitize_user_input(raw_text: str) -> tuple[str, bool]:
    """Validate and safely truncate user-supplied request text.

    Args:
        raw_text: Text pasted by the user into the input box.

    Returns:
        Tuple of ``(cleaned_text, was_truncated)`` where ``cleaned_text`` is
        stripped of leading/trailing whitespace and capped at ``MAX_INPUT_CHARS``.
    """
    cleaned = raw_text.strip()
    if len(cleaned) > MAX_INPUT_CHARS:
        return cleaned[:MAX_INPUT_CHARS], True
    return cleaned, False


def classify_request(classifier: Any, text: str) -> dict[str, Any]:
    """Classify one non-empty request string and return structured output.

    Args:
        classifier: Cached Hugging Face ``TextClassificationPipeline``.
        text: Cleaned, non-empty request or log string.

    Returns:
        Dictionary with normalized ``label``, ``confidence_pct``, ``title``,
        ``severity``, and ``guidance``.

    Raises:
        ValueError: If the model returns an unrecognised class label.
    """
    raw_result = classifier(
        text,
        truncation=True,
        max_length=MAX_TOKEN_LENGTH,
    )[0]
    raw_label = str(raw_result.get("label", "")).strip().lower()
    normalized_label = RAW_LABEL_NORMALIZATION.get(raw_label)
    if normalized_label is None:
        raise ValueError(f"Unrecognised model output label: {raw_result.get('label')!r}")
    confidence_pct = float(raw_result.get("score", 0.0)) * 100.0
    display_meta = LABEL_DISPLAY[normalized_label]

    return {
        "label": normalized_label,
        "confidence_pct": confidence_pct,
        "title": display_meta["title"],
        "severity": display_meta["severity"],
        "guidance": display_meta["guidance"],
    }


def truncate_preview(text: str, max_chars: int = PREVIEW_CHARS) -> str:
    """Create a concise single-line preview of long request text for display.

    Args:
        text: Cleaned input text.
        max_chars: Maximum character length of the preview.

    Returns:
        Single-line preview string truncated with an ellipsis if needed.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[: max_chars - 3]}..."


def render_result(result: dict[str, Any], preview_text: str) -> None:
    """Render the classification outcome in plain language for a non-technical reader.

    Args:
        result: Structured classification dictionary returned by ``classify_request``.
        preview_text: Truncated preview of the analysed request.

    Returns:
        None.
    """
    st.subheader("Classification Result")
    col_label, col_conf = st.columns(2)
    col_label.metric("Predicted Class", result["label"].upper())
    col_conf.metric("Confidence", f"{result['confidence_pct']:.2f}%")

    if result["severity"] == "error":
        st.error(f"**{result['title']}** ({result['confidence_pct']:.2f}% confidence)")
    else:
        st.success(f"**{result['title']}** ({result['confidence_pct']:.2f}% confidence)")

    st.write(result["guidance"])
    st.caption(f"Analysed request preview: `{preview_text}`")


# ---------------------------------------------------------------------------
# Main Streamlit application
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the Streamlit Web-Attack Detection application.

    Args:
        None.

    Returns:
        None.
    """
    print_patch_banner()

    st.set_page_config(
        page_title="ISOM5160 HW3 — Web-Attack Detector",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("🛡️ Web-Attack Detection Prototype")
    st.markdown(f"**Student ID:** `{STUDENT_ID}` &nbsp;|&nbsp; **Version:** `{PATCH_VERSION}`")
    st.info(
        "Note: This application is a teaching prototype developed for ISOM5160, "
        "not a production security control."
    )

    model_source = os.environ.get("LOCAL_MODEL_PATH", MODEL_HUB_ID)
    st.caption(f"Model repository: `{MODEL_HUB_ID}`")

    with st.expander("Try a sample HTTP request or log entry"):
        selected_example = st.selectbox(
            "Choose an example to pre-fill",
            options=[item["name"] for item in EXAMPLE_REQUESTS],
        )
        if st.button("Load Example"):
            chosen_text = next(
                item["text"]
                for item in EXAMPLE_REQUESTS
                if item["name"] == selected_example
            )
            st.session_state["request_input"] = chosen_text

    user_text = st.text_area(
        "Paste an HTTP request line, query string, URL path, or server log entry:",
        key="request_input",
        height=160,
        placeholder=(
            "e.g., GET /search?q=1' OR '1'='1 HTTP/1.1  or  "
            "GET /products?id=42 HTTP/1.1"
        ),
    )

    if st.button("Classify Request", type="primary"):
        cleaned_text, was_truncated = sanitize_user_input(user_text)
        if not cleaned_text:
            st.warning("Please enter a non-empty HTTP request, query string, or log entry.")
            return

        if was_truncated:
            st.warning(
                f"Input exceeded {MAX_INPUT_CHARS:,} characters and was truncated "
                f"safely before classification (model max length: {MAX_TOKEN_LENGTH} tokens)."
            )

        try:
            classifier = load_classifier(model_source)
            result = classify_request(classifier, cleaned_text)
        except ValueError as exc:
            st.error(
                "Classification error: the model returned an unrecognised class label "
                "and could not classify this input safely."
            )
            st.caption(f"Technical detail: {exc}")
            return
        except Exception as exc:
            st.error(
                "Unable to load or run the fine-tuned model right now. "
                "Please verify the Hugging Face repository ID and token configuration."
            )
            st.caption(f"Technical detail: {type(exc).__name__}")
            return

        render_result(result, truncate_preview(cleaned_text))


if __name__ == "__main__":
    main()
