"""Provider auto-detection and token-usage extraction for vcr-llm.

Identifies which of 14 supported LLM providers is being called and normalises
token-usage data from both streaming and non-streaming responses into a common
``{"prompt_tokens": int, "completion_tokens": int, "total_tokens": int}`` dict.

This module is stdlib-only (json, urllib.parse) and requires Python 3.10+.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    """Detected provider information.

    Attributes:
        name: Canonical provider identifier, e.g. ``"openai"``, ``"anthropic"``.
        format: Wire-format family used to parse requests/responses.
            One of ``"openai"``, ``"anthropic"``, ``"gemini"``, ``"cohere"``,
            ``"ollama_native"``, ``"bedrock_converse"``.
        streaming_protocol: SSE/NDJSON variant used for streaming responses.
            One of ``"sse_data_done"``, ``"sse_anthropic"``, ``"sse_gemini"``,
            ``"sse_cohere"``, ``"ndjson"``.
    """

    name: str
    format: str
    streaming_protocol: str


# ---------------------------------------------------------------------------
# URL pattern table
# ---------------------------------------------------------------------------

# Each entry is (hostname_fragment, ProviderInfo).  Detection uses `in` on the
# parsed hostname so both exact and suffix matches work without regex.
_URL_PATTERNS: list[tuple[str, ProviderInfo]] = [
    ("api.openai.com",                  ProviderInfo("openai",          "openai",            "sse_data_done")),
    ("api.anthropic.com",               ProviderInfo("anthropic",       "anthropic",         "sse_anthropic")),
    ("api.mistral.ai",                  ProviderInfo("mistral",         "openai",            "sse_data_done")),
    ("api.cohere.com",                  ProviderInfo("cohere",          "cohere",            "sse_cohere")),
    ("api.deepseek.com",                ProviderInfo("deepseek",        "openai",            "sse_data_done")),
    ("api.together.xyz",                ProviderInfo("together",        "openai",            "sse_data_done")),
    ("api.groq.com",                    ProviderInfo("groq",            "openai",            "sse_data_done")),
    ("api.fireworks.ai",                ProviderInfo("fireworks",       "openai",            "sse_data_done")),
    ("openrouter.ai",                   ProviderInfo("openrouter",      "openai",            "sse_data_done")),
    ("generativelanguage.googleapis.com", ProviderInfo("gemini",        "gemini",            "sse_gemini")),
    ("aiplatform.googleapis.com",       ProviderInfo("gemini_vertex",   "gemini",            "sse_gemini")),
    ("openai.azure.com",                ProviderInfo("azure_openai",    "openai",            "sse_data_done")),
    ("bedrock-runtime",                 ProviderInfo("bedrock",         "bedrock_converse",  "sse_data_done")),
]

_OLLAMA_PORT: int = 11434

_UNKNOWN_OPENAI_COMPAT: ProviderInfo = ProviderInfo("unknown",            "openai", "sse_data_done")
_LITELLM_OR_CUSTOM:     ProviderInfo = ProviderInfo("litellm_or_custom",  "openai", "sse_data_done")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _parse_url(url: str) -> tuple[str, int, str]:
    """Extract hostname, port, and path from a URL string.

    Args:
        url: Absolute URL string.

    Returns:
        A 3-tuple of ``(hostname, port, path)`` where ``hostname`` is
        lowercased, ``port`` is ``-1`` when not explicitly specified, and
        ``path`` is the URL path component (may be empty string).
    """
    parsed = urlparse(url)
    hostname: str = (parsed.hostname or "").lower()
    port: int = parsed.port if parsed.port is not None else -1
    path: str = parsed.path or ""
    return hostname, port, path


def _match_header_fallback(headers: dict[str, str]) -> ProviderInfo | None:
    """Attempt provider detection from request headers.

    Args:
        headers: Request headers dict (keys need not be lowercased beforehand).

    Returns:
        A :class:`ProviderInfo` when a recognisable header is found, else
        ``None``.
    """
    lowered: dict[str, str] = {k.lower(): v for k, v in headers.items()}

    if "anthropic-version" in lowered:
        return ProviderInfo("anthropic", "anthropic", "sse_anthropic")

    if "api-key" in lowered and "authorization" not in lowered:
        return ProviderInfo("azure_openai", "openai", "sse_data_done")

    if "x-goog-api-key" in lowered:
        return ProviderInfo("gemini", "gemini", "sse_gemini")

    # Anthropic standalone x-api-key (no authorization header)
    if "x-api-key" in lowered and "authorization" not in lowered:
        return ProviderInfo("anthropic", "anthropic", "sse_anthropic")

    return None


# ---------------------------------------------------------------------------
# Public API — detection
# ---------------------------------------------------------------------------


def detect_provider(
    url: str,
    headers: dict[str, str] | None = None,
) -> ProviderInfo:
    """Identify the LLM provider from a request URL and optional headers.

    Detection proceeds in the following order:

    1. Parse the URL and attempt hostname matching against ``_URL_PATTERNS``.
    2. Special-case Ollama (port 11434) and localhost/127.0.0.1 hosts.
    3. Fall back to header inspection when the URL alone is ambiguous.
    4. Return ``_UNKNOWN_OPENAI_COMPAT`` as a safe default.

    Args:
        url: Absolute URL of the outbound HTTP request.
        headers: Optional request headers used as a secondary signal.

    Returns:
        A :class:`ProviderInfo` describing the detected provider.
    """
    if not url:
        return _UNKNOWN_OPENAI_COMPAT

    hostname, port, path = _parse_url(url)

    # ------------------------------------------------------------------
    # 1. Ollama: any host on port 11434
    # ------------------------------------------------------------------
    if port == _OLLAMA_PORT:
        if "/v1/" in path:
            return ProviderInfo("ollama", "openai", "sse_data_done")
        return ProviderInfo("ollama", "ollama_native", "ndjson")

    # ------------------------------------------------------------------
    # 2. Table-driven hostname match
    # ------------------------------------------------------------------
    for fragment, info in _URL_PATTERNS:
        # Exact match or proper subdomain (dot-separated prefix).
        if hostname == fragment or hostname.endswith("." + fragment):
            return info
        # Region-prefixed Google AI Platform hostnames use a hyphen separator
        # (e.g. ``us-central1-aiplatform.googleapis.com``), and bare service
        # labels like ``bedrock-runtime`` appear as the leftmost DNS component
        # (e.g. ``bedrock-runtime.us-east-1.amazonaws.com``).
        if "." not in fragment and hostname.startswith(fragment + "."):
            return info
        if "." in fragment and hostname.endswith("-" + fragment):
            return info

    # ------------------------------------------------------------------
    # 3. Other localhost / 127.0.0.1 — treat as LiteLLM or custom proxy
    # ------------------------------------------------------------------
    if hostname in ("localhost", "127.0.0.1", "::1") or hostname.startswith("localhost"):
        return _LITELLM_OR_CUSTOM

    # ------------------------------------------------------------------
    # 4. Header fallback
    # ------------------------------------------------------------------
    if headers:
        result = _match_header_fallback(headers)
        if result is not None:
            return result

    # ------------------------------------------------------------------
    # 5. Default: assume OpenAI-compatible
    # ------------------------------------------------------------------
    return _UNKNOWN_OPENAI_COMPAT


def detect_provider_from_response(body: dict[str, Any]) -> ProviderInfo:
    """Identify the LLM provider from response body fingerprints.

    Used as a fallback when the originating URL is unavailable (e.g. when
    loading a cassette recorded by another tool).

    Fingerprint priority order:

    1. ``type == "message"`` + ``stop_reason`` → Anthropic
    2. ``candidates`` list at root → Gemini
    3. ``x_groq`` field → Groq
    4. ``perf_metrics`` field → Fireworks
    5. ``native_finish_reason`` inside ``choices`` → OpenRouter
    6. ``prompt_eval_count`` + ``eval_count`` → Ollama
    7. ``billed_units`` inside ``usage`` → Cohere
    8. ``output.message.content`` structure → Bedrock
    9. Default → OpenAI-compatible

    Args:
        body: Parsed JSON response body dict.

    Returns:
        A :class:`ProviderInfo` for the detected provider.
    """
    if not body:
        return _UNKNOWN_OPENAI_COMPAT

    # Anthropic
    if body.get("type") == "message" and "stop_reason" in body:
        return ProviderInfo("anthropic", "anthropic", "sse_anthropic")

    # Gemini
    if isinstance(body.get("candidates"), list):
        return ProviderInfo("gemini", "gemini", "sse_gemini")

    # Groq
    if "x_groq" in body:
        return ProviderInfo("groq", "openai", "sse_data_done")

    # Fireworks
    if "perf_metrics" in body:
        return ProviderInfo("fireworks", "openai", "sse_data_done")

    # OpenRouter — look inside first choice for native_finish_reason
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict) and "native_finish_reason" in first:
            return ProviderInfo("openrouter", "openai", "sse_data_done")

    # Ollama (non-streaming / native format)
    if "prompt_eval_count" in body and "eval_count" in body:
        return ProviderInfo("ollama", "ollama_native", "ndjson")

    # Cohere
    usage = body.get("usage", {})
    if isinstance(usage, dict) and "billed_units" in usage:
        return ProviderInfo("cohere", "cohere", "sse_cohere")

    # Bedrock Converse
    output = body.get("output")
    if isinstance(output, dict):
        msg = output.get("message", {})
        if isinstance(msg, dict) and "content" in msg:
            return ProviderInfo("bedrock", "bedrock_converse", "sse_data_done")

    return _UNKNOWN_OPENAI_COMPAT


# ---------------------------------------------------------------------------
# Public API — non-streaming usage extraction
# ---------------------------------------------------------------------------


def extract_usage(
    body: dict[str, Any],
    provider: str = "unknown",
) -> dict[str, int] | None:
    """Extract normalised token-usage counts from a non-streaming response body.

    Returns a dict with keys ``"prompt_tokens"``, ``"completion_tokens"``, and
    ``"total_tokens"``, or ``None`` when usage data cannot be found.

    Args:
        body: Parsed JSON response body dict.
        provider: Canonical provider name returned by :func:`detect_provider`.
            Drives provider-specific field path selection.

    Returns:
        Normalised usage dict, or ``None`` when no usage data is present.
    """
    if not body:
        return None

    # ------------------------------------------------------------------
    # Anthropic
    # ------------------------------------------------------------------
    if provider == "anthropic":
        usage = body.get("usage", {})
        if not isinstance(usage, dict):
            return None
        inp: int = usage.get("input_tokens", 0)
        out: int = usage.get("output_tokens", 0)
        return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}

    # ------------------------------------------------------------------
    # Gemini / Vertex AI
    # ------------------------------------------------------------------
    if provider in ("gemini", "gemini_vertex"):
        meta = body.get("usageMetadata", {})
        if not isinstance(meta, dict):
            return None
        inp = meta.get("promptTokenCount", 0)
        out = meta.get("candidatesTokenCount", 0)
        total: int = meta.get("totalTokenCount", inp + out)
        return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": total}

    # ------------------------------------------------------------------
    # Cohere
    # ------------------------------------------------------------------
    if provider == "cohere":
        usage = body.get("usage", {})
        if not isinstance(usage, dict):
            return None
        tokens = usage.get("tokens", usage.get("billed_units", {}))
        if not isinstance(tokens, dict):
            tokens = {}
        inp = tokens.get("input_tokens", 0)
        out = tokens.get("output_tokens", 0)
        return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}

    # ------------------------------------------------------------------
    # Ollama (native format)
    # ------------------------------------------------------------------
    if provider == "ollama":
        inp = body.get("prompt_eval_count", 0)
        out = body.get("eval_count", 0)
        return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}

    # ------------------------------------------------------------------
    # Bedrock Converse
    # ------------------------------------------------------------------
    if provider == "bedrock":
        usage = body.get("usage", {})
        if not isinstance(usage, dict):
            return None
        inp = usage.get("inputTokens", 0)
        out = usage.get("outputTokens", 0)
        total = usage.get("totalTokens", inp + out)
        return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": total}

    # ------------------------------------------------------------------
    # OpenAI-compatible fallback
    # (openai, azure_openai, mistral, deepseek, groq, fireworks, together,
    #  openrouter, litellm_or_custom, unknown)
    # ------------------------------------------------------------------
    usage = body.get("usage")
    if not isinstance(usage, dict) or not usage:
        return None
    return {
        "prompt_tokens":    usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens":     usage.get("total_tokens", 0),
    }


# ---------------------------------------------------------------------------
# Public API — streaming usage extraction
# ---------------------------------------------------------------------------


def _parse_sse_json(line: str) -> dict[str, Any] | None:
    """Parse a single ``data: {...}`` SSE line into a dict.

    Args:
        line: Raw SSE text line, potentially with leading ``data:`` prefix.

    Returns:
        Parsed dict, or ``None`` on parse failure or ``[DONE]`` sentinel.
    """
    stripped = line.strip()
    if stripped.startswith("data:"):
        stripped = stripped[5:].strip()
    if not stripped or stripped == "[DONE]":
        return None
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def extract_streaming_usage(
    chunks: list[str],
    provider: str = "unknown",
) -> dict[str, int] | None:
    """Extract normalised token-usage counts from streaming response chunks.

    Each entry in *chunks* is a raw SSE line or NDJSON line exactly as
    received from the provider.  The function applies the correct parsing
    strategy based on *provider*.

    Supported streaming protocols by provider:

    * **sse_data_done** (OpenAI + compatible): scans for the terminal chunk
      where ``choices`` is ``[]`` and ``usage`` is populated.
    * **sse_anthropic**: accumulates ``input_tokens`` from the
      ``message_start`` event and ``output_tokens`` from ``message_delta``.
    * **sse_gemini**: extracts ``usageMetadata`` from the final parseable
      chunk.
    * **sse_cohere**: reads ``delta.usage.tokens`` from the ``message-end``
      event.
    * **ndjson** (Ollama): reads ``prompt_eval_count`` / ``eval_count`` from
      the line where ``done`` is ``true``.

    Args:
        chunks: List of raw streaming lines from the response body.
        provider: Canonical provider name returned by :func:`detect_provider`.

    Returns:
        Normalised usage dict, or ``None`` when usage data cannot be found.
    """
    if not chunks:
        return None

    # ------------------------------------------------------------------
    # sse_data_done — OpenAI and all OpenAI-compatible providers
    # ------------------------------------------------------------------
    if provider not in ("anthropic", "gemini", "gemini_vertex", "cohere", "ollama"):
        for line in chunks:
            obj = _parse_sse_json(line)
            if obj is None:
                continue
            choices = obj.get("choices")
            usage = obj.get("usage")
            if isinstance(choices, list) and len(choices) == 0 and isinstance(usage, dict):
                return {
                    "prompt_tokens":    usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens":     usage.get("total_tokens", 0),
                }
        return None

    # ------------------------------------------------------------------
    # sse_anthropic
    # ------------------------------------------------------------------
    if provider == "anthropic":
        input_tokens: int = 0
        output_tokens: int = 0
        found: bool = False

        for line in chunks:
            obj = _parse_sse_json(line)
            if obj is None:
                continue
            event_type = obj.get("type")

            if event_type == "message_start":
                msg = obj.get("message", {})
                if isinstance(msg, dict):
                    usage_block = msg.get("usage", {})
                    if isinstance(usage_block, dict):
                        input_tokens = usage_block.get("input_tokens", 0)
                        found = True

            elif event_type == "message_delta":
                usage_block = obj.get("usage", {})
                if isinstance(usage_block, dict):
                    output_tokens = usage_block.get("output_tokens", 0)
                    found = True

        if not found:
            return None
        return {
            "prompt_tokens":    input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens":     input_tokens + output_tokens,
        }

    # ------------------------------------------------------------------
    # sse_gemini
    # ------------------------------------------------------------------
    if provider in ("gemini", "gemini_vertex"):
        last_meta: dict[str, Any] | None = None
        for line in chunks:
            obj = _parse_sse_json(line)
            if obj is None:
                continue
            if "usageMetadata" in obj:
                last_meta = obj["usageMetadata"]

        if not isinstance(last_meta, dict):
            return None
        inp: int = last_meta.get("promptTokenCount", 0)
        out: int = last_meta.get("candidatesTokenCount", 0)
        total: int = last_meta.get("totalTokenCount", inp + out)
        return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": total}

    # ------------------------------------------------------------------
    # sse_cohere
    # ------------------------------------------------------------------
    if provider == "cohere":
        for line in chunks:
            obj = _parse_sse_json(line)
            if obj is None:
                continue
            # Cohere SSE uses event_type field
            if obj.get("event_type") == "message-end":
                delta = obj.get("delta", {})
                if not isinstance(delta, dict):
                    continue
                usage_block = delta.get("usage", {})
                if not isinstance(usage_block, dict):
                    continue
                tokens = usage_block.get("tokens", {})
                if not isinstance(tokens, dict):
                    continue
                inp = tokens.get("input_tokens", 0)
                out = tokens.get("output_tokens", 0)
                return {
                    "prompt_tokens":    inp,
                    "completion_tokens": out,
                    "total_tokens":     inp + out,
                }
        return None

    # ------------------------------------------------------------------
    # ndjson — Ollama native
    # ------------------------------------------------------------------
    if provider == "ollama":
        for line in chunks:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("done") is True:
                inp = obj.get("prompt_eval_count", 0)
                out = obj.get("eval_count", 0)
                return {
                    "prompt_tokens":    inp,
                    "completion_tokens": out,
                    "total_tokens":     inp + out,
                }
        return None

    return None
