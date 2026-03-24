"""SSE stream capture and replay for vcr-llm.

This module is the key differentiator versus VCR.py: it preserves SSE frame
boundaries that VCR.py loses by treating the response body as a flat blob.

Supported streaming protocols:
- ``sse_data_done``  — OpenAI, Mistral, DeepSeek, Groq, Fireworks, Together,
                       Azure, OpenRouter, LiteLLM, any OpenAI-compat provider
- ``sse_anthropic``  — Anthropic (named ``event:`` lines + ``data:`` lines)
- ``sse_gemini``     — Google Gemini (``data:`` lines with ``candidates`` body)
- ``sse_cohere``     — Cohere (``data:`` lines with ``type`` event fields)
- ``ndjson``         — Ollama native (newline-delimited JSON, no ``data:`` prefix)

Python 3.10+, stdlib-only (json, time, asyncio).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _split_sse_frames(text: str) -> tuple[list[str], str]:
    """Split *text* on ``\\n\\n`` SSE frame boundaries.

    Args:
        text: Accumulated buffer text that may contain zero or more complete
              SSE frames plus a trailing partial frame.

    Returns:
        A 2-tuple ``(complete_frames, remainder)`` where *complete_frames* is
        a list of strings each ending with ``\\n\\n``, and *remainder* is the
        leftover text that does not yet form a complete frame.
    """
    frames: list[str] = []
    while "\n\n" in text:
        frame, text = text.split("\n\n", 1)
        # Re-attach the double-newline so consumers can detect boundaries.
        frames.append(frame + "\n\n")
    return frames, text


def _split_ndjson_lines(text: str) -> tuple[list[str], str]:
    """Split *text* on single ``\\n`` boundaries for NDJSON streams.

    Args:
        text: Accumulated buffer text that may contain zero or more complete
              NDJSON lines plus a trailing partial line.

    Returns:
        A 2-tuple ``(complete_lines, remainder)`` where *complete_lines* is a
        list of non-empty line strings, and *remainder* is any trailing partial
        line without a terminating ``\\n``.
    """
    lines: list[str] = []
    while "\n" in text:
        line, text = text.split("\n", 1)
        stripped = line.strip()
        if stripped:
            lines.append(stripped)
    return lines, text


def _looks_like_ndjson(chunks: list[str]) -> bool:
    """Return True when every non-empty chunk is valid JSON without a ``data:`` prefix.

    Args:
        chunks: List of recorded chunk strings to inspect.

    Returns:
        ``True`` only when all non-empty chunks parse as JSON and none starts
        with ``data:``.
    """
    if not chunks:
        return False
    for chunk in chunks:
        stripped = chunk.strip()
        if not stripped:
            continue
        if stripped.startswith("data:"):
            return False
        try:
            json.loads(stripped)
        except json.JSONDecodeError:
            return False
    return True


def _safe_json(text: str) -> dict[str, Any] | None:
    """Parse *text* as JSON, returning ``None`` on any error.

    Args:
        text: Raw string that may or may not be valid JSON.

    Returns:
        Parsed dict, or ``None`` when parsing fails or result is not a dict.
    """
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
        return None
    except (json.JSONDecodeError, ValueError):
        return None


def _extract_data_payload(chunk: str) -> str | None:
    """Return the JSON payload after the ``data: `` prefix in an SSE chunk.

    Handles multi-line chunks by finding the first ``data:`` line.

    Args:
        chunk: A complete SSE frame string (may contain ``event:``, ``id:``,
               and ``data:`` lines separated by ``\\n``).

    Returns:
        The payload string after ``data: ``, or ``None`` when no ``data:``
        line is present.
    """
    for line in chunk.splitlines():
        if line.startswith("data:"):
            return line[len("data:"):].strip()
    return None


# ---------------------------------------------------------------------------
# Public API — synchronous capture / replay
# ---------------------------------------------------------------------------


def capture_sse_chunks(raw_iter: Iterator[bytes]) -> list[str]:
    """Consume a raw-byte iterator and return a list of complete SSE frames.

    Each element of the returned list is a complete SSE frame string that ends
    with ``\\n\\n``.  For NDJSON streams (Ollama), each element is a single
    JSON line without a ``data:`` prefix.

    Partial frames that span HTTP chunk boundaries are buffered until the
    double-newline terminator arrives.

    Args:
        raw_iter: Iterator of raw bytes from an HTTP response body.  Typically
                  obtained from ``response.iter_content()`` or equivalent.

    Returns:
        List of complete SSE frame strings, or NDJSON line strings, in the
        order they arrived.
    """
    buffer: str = ""
    frames: list[str] = []
    is_ndjson: bool | None = None  # determined on first non-empty chunk

    for raw_chunk in raw_iter:
        if not raw_chunk:
            continue
        buffer += raw_chunk.decode("utf-8", errors="replace")

        # Determine protocol on first content if not yet decided.
        if is_ndjson is None:
            stripped = buffer.lstrip()
            if stripped and not stripped.startswith("data:") and not stripped.startswith("event:"):
                # Tentatively treat as NDJSON; confirmed if JSON parses.
                try:
                    json.loads(stripped.split("\n")[0].strip())
                    is_ndjson = True
                except (json.JSONDecodeError, ValueError):
                    is_ndjson = False
            else:
                is_ndjson = False

        if is_ndjson:
            complete, buffer = _split_ndjson_lines(buffer)
            frames.extend(complete)
        else:
            complete, buffer = _split_sse_frames(buffer)
            frames.extend(complete)

    # Flush any remaining content in the buffer.
    remainder = buffer.strip()
    if remainder:
        if is_ndjson:
            frames.append(remainder)
        else:
            # Append incomplete frame as-is; downstream parsers handle it.
            frames.append(remainder + "\n\n")

    return frames


async def async_capture_sse_chunks(raw_aiter: AsyncIterator[bytes]) -> list[str]:
    """Consume an async raw-byte iterator and return a list of complete SSE frames.

    Async counterpart of :func:`capture_sse_chunks`.  Shares the same
    buffering and protocol-detection logic.

    Args:
        raw_aiter: Async iterator of raw bytes from an HTTP response body.
                   Typically obtained from ``response.aiter_bytes()`` or
                   equivalent in httpx / aiohttp.

    Returns:
        List of complete SSE frame strings, or NDJSON line strings, in the
        order they arrived.
    """
    buffer: str = ""
    frames: list[str] = []
    is_ndjson: bool | None = None

    async for raw_chunk in raw_aiter:
        if not raw_chunk:
            continue
        buffer += raw_chunk.decode("utf-8", errors="replace")

        if is_ndjson is None:
            stripped = buffer.lstrip()
            if stripped and not stripped.startswith("data:") and not stripped.startswith("event:"):
                try:
                    json.loads(stripped.split("\n")[0].strip())
                    is_ndjson = True
                except (json.JSONDecodeError, ValueError):
                    is_ndjson = False
            else:
                is_ndjson = False

        if is_ndjson:
            complete, buffer = _split_ndjson_lines(buffer)
            frames.extend(complete)
        else:
            complete, buffer = _split_sse_frames(buffer)
            frames.extend(complete)

    remainder = buffer.strip()
    if remainder:
        if is_ndjson:
            frames.append(remainder)
        else:
            frames.append(remainder + "\n\n")

    return frames


# ---------------------------------------------------------------------------
# Public API — synchronous / async replay
# ---------------------------------------------------------------------------


def replay_sse_chunks(
    chunks: list[str],
    *,
    simulate_delay: bool = False,
    delay_per_chunk_ms: float = 0.0,
) -> Iterator[bytes]:
    """Yield recorded SSE chunks as raw bytes, optionally with artificial delay.

    Args:
        chunks: List of SSE frame strings previously produced by
                :func:`capture_sse_chunks`.
        simulate_delay: When ``True``, insert a blocking sleep between each
                        yielded chunk to mimic real-time streaming latency.
        delay_per_chunk_ms: Duration of the per-chunk sleep in milliseconds.
                            Ignored when *simulate_delay* is ``False``.

    Yields:
        Each recorded chunk encoded as UTF-8 bytes.
    """
    delay_s = delay_per_chunk_ms / 1000.0

    for chunk in chunks:
        if simulate_delay and delay_per_chunk_ms > 0:
            time.sleep(delay_s)
        yield chunk.encode("utf-8")


async def async_replay_sse_chunks(
    chunks: list[str],
    *,
    simulate_delay: bool = False,
    delay_per_chunk_ms: float = 0.0,
) -> AsyncIterator[bytes]:
    """Yield recorded SSE chunks as raw bytes asynchronously.

    Async counterpart of :func:`replay_sse_chunks`.

    Args:
        chunks: List of SSE frame strings previously produced by
                :func:`async_capture_sse_chunks` or :func:`capture_sse_chunks`.
        simulate_delay: When ``True``, insert a non-blocking ``asyncio.sleep``
                        between each yielded chunk.
        delay_per_chunk_ms: Duration of the per-chunk sleep in milliseconds.
                            Ignored when *simulate_delay* is ``False``.

    Yields:
        Each recorded chunk encoded as UTF-8 bytes.
    """
    delay_s = delay_per_chunk_ms / 1000.0

    for chunk in chunks:
        if simulate_delay and delay_per_chunk_ms > 0:
            await asyncio.sleep(delay_s)
        yield chunk.encode("utf-8")


# ---------------------------------------------------------------------------
# Public API — protocol detection
# ---------------------------------------------------------------------------

def detect_streaming_protocol(chunks: list[str]) -> str:
    """Detect which streaming protocol was used for a list of recorded chunks.

    Inspection is done on the raw chunk strings; JSON is only parsed when
    needed for disambiguation.

    Detection rules (applied in priority order):

    1. Any chunk starts with ``event:`` → ``"sse_anthropic"``
    2. Any ``data:`` payload contains ``"candidates"`` → ``"sse_gemini"``
    3. Any ``data:`` payload contains ``"content-delta"`` or
       ``"message-start"`` (Cohere event types) → ``"sse_cohere"``
    4. No chunk starts with ``data:`` and all non-empty chunks are valid JSON
       → ``"ndjson"``
    5. Any chunk starts with ``data:`` → ``"sse_data_done"``
    6. Fallback → ``"unknown"``

    Args:
        chunks: List of SSE frame strings as captured by
                :func:`capture_sse_chunks`.

    Returns:
        One of ``"sse_data_done"``, ``"sse_anthropic"``, ``"sse_gemini"``,
        ``"sse_cohere"``, ``"ndjson"``, or ``"unknown"``.
    """
    if not chunks:
        return "unknown"

    has_data_prefix = False
    has_event_prefix = False
    has_candidates = False
    has_cohere_marker = False

    for chunk in chunks:
        stripped = chunk.strip()
        if not stripped:
            continue

        for line in stripped.splitlines():
            line_stripped = line.strip()
            if line_stripped.startswith("event:"):
                has_event_prefix = True
            if line_stripped.startswith("data:"):
                has_data_prefix = True
                payload = line_stripped[len("data:"):].strip()
                if '"candidates"' in payload:
                    has_candidates = True
                if '"content-delta"' in payload or '"message-start"' in payload:
                    has_cohere_marker = True

    if has_event_prefix:
        return "sse_anthropic"
    if has_candidates:
        return "sse_gemini"
    if has_cohere_marker:
        return "sse_cohere"
    if not has_data_prefix and _looks_like_ndjson(chunks):
        return "ndjson"
    if has_data_prefix:
        return "sse_data_done"
    return "unknown"


# ---------------------------------------------------------------------------
# Public API — content extraction
# ---------------------------------------------------------------------------


def parse_sse_content(
    chunks: list[str],
    protocol: str | None = None,
) -> str:
    """Extract and concatenate the assistant text content from SSE chunks.

    Iterates over every chunk, parses the relevant JSON fields for the
    detected (or supplied) protocol, and concatenates all text deltas in
    order.  Non-content chunks (e.g. ``data: [DONE]``, role-only deltas,
    usage-only chunks) are silently skipped.

    Args:
        chunks: List of SSE frame strings as captured by
                :func:`capture_sse_chunks`.
        protocol: One of the protocol strings returned by
                  :func:`detect_streaming_protocol`.  When ``None`` the
                  protocol is auto-detected.

    Returns:
        The full concatenated text of the assistant reply.
    """
    if not chunks:
        return ""

    proto = protocol if protocol is not None else detect_streaming_protocol(chunks)
    parts: list[str] = []

    if proto == "sse_data_done":
        for chunk in chunks:
            payload = _extract_data_payload(chunk)
            if payload is None or payload == "[DONE]":
                continue
            obj = _safe_json(payload)
            if obj is None:
                continue
            choices = obj.get("choices")
            if not choices or not isinstance(choices, list):
                continue
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            if isinstance(delta, dict):
                text = delta.get("content")
                if text:
                    parts.append(text)

    elif proto == "sse_anthropic":
        for chunk in chunks:
            # Extract event type from the `event:` line.
            event_type: str | None = None
            data_payload: str | None = None
            for line in chunk.splitlines():
                line = line.strip()
                if line.startswith("event:"):
                    event_type = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_payload = line[len("data:"):].strip()

            if event_type != "content_block_delta" or data_payload is None:
                continue
            obj = _safe_json(data_payload)
            if obj is None:
                continue
            delta = obj.get("delta")
            if isinstance(delta, dict):
                text = delta.get("text")
                if text:
                    parts.append(text)

    elif proto == "sse_gemini":
        for chunk in chunks:
            payload = _extract_data_payload(chunk)
            if payload is None:
                continue
            obj = _safe_json(payload)
            if obj is None:
                continue
            candidates = obj.get("candidates")
            if not candidates or not isinstance(candidates, list):
                continue
            try:
                text = candidates[0]["content"]["parts"][0].get("text")
                if text:
                    parts.append(text)
            except (KeyError, IndexError, TypeError):
                continue

    elif proto == "sse_cohere":
        for chunk in chunks:
            payload = _extract_data_payload(chunk)
            if payload is None:
                continue
            obj = _safe_json(payload)
            if obj is None:
                continue
            if obj.get("type") != "content-delta":
                continue
            try:
                text = obj["delta"]["message"]["content"].get("text")
                if text:
                    parts.append(text)
            except (KeyError, TypeError):
                continue

    elif proto == "ndjson":
        for chunk in chunks:
            stripped = chunk.strip()
            if not stripped:
                continue
            obj = _safe_json(stripped)
            if obj is None:
                continue
            message = obj.get("message")
            if isinstance(message, dict):
                text = message.get("content")
                if text:
                    parts.append(text)
            elif isinstance(message, str) and message:
                parts.append(message)

    return "".join(parts)


# ---------------------------------------------------------------------------
# Public API — usage extraction
# ---------------------------------------------------------------------------


def parse_sse_usage(
    chunks: list[str],
    protocol: str | None = None,
) -> dict[str, int] | None:
    """Extract token usage counts from streaming SSE chunks.

    Each provider embeds usage data in a different location within the stream.
    This function knows where to look for each protocol.

    Provider locations:

    - **sse_data_done** (OpenAI + compat): Final chunk where ``choices`` is
      ``[]`` carries ``usage.prompt_tokens`` and ``usage.completion_tokens``.
    - **sse_anthropic**: ``message_start`` event has
      ``message.usage.input_tokens``; ``message_delta`` event has
      ``usage.output_tokens``.
    - **sse_gemini**: Final chunk with ``usageMetadata`` carries
      ``promptTokenCount`` and ``candidatesTokenCount``.
    - **sse_cohere**: ``message-end`` event carries
      ``delta.usage.tokens.input_tokens`` and
      ``delta.usage.tokens.output_tokens``.
    - **ndjson** (Ollama): Final line where ``done == true`` carries
      ``prompt_eval_count`` and ``eval_count``.

    Args:
        chunks: List of SSE frame strings as captured by
                :func:`capture_sse_chunks`.
        protocol: Protocol identifier.  Auto-detected when ``None``.

    Returns:
        Dict with keys ``"prompt_tokens"``, ``"completion_tokens"``, and
        ``"total_tokens"`` (all ``int``), or ``None`` when no usage data is
        found.
    """
    if not chunks:
        return None

    proto = protocol if protocol is not None else detect_streaming_protocol(chunks)

    if proto == "sse_data_done":
        for chunk in reversed(chunks):
            payload = _extract_data_payload(chunk)
            if payload is None or payload == "[DONE]":
                continue
            obj = _safe_json(payload)
            if obj is None:
                continue
            usage = obj.get("usage")
            choices = obj.get("choices")
            # OpenAI places usage on the chunk where choices == [].
            if isinstance(usage, dict) and isinstance(choices, list) and len(choices) == 0:
                prompt = int(usage.get("prompt_tokens", 0))
                completion = int(usage.get("completion_tokens", 0))
                return {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }
            # Fallback: some compat providers omit the empty choices guard.
            if isinstance(usage, dict) and "prompt_tokens" in usage:
                prompt = int(usage.get("prompt_tokens", 0))
                completion = int(usage.get("completion_tokens", 0))
                return {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }
        return None

    if proto == "sse_anthropic":
        input_tokens: int | None = None
        output_tokens: int | None = None

        for chunk in chunks:
            event_type: str | None = None
            data_payload: str | None = None
            for line in chunk.splitlines():
                line = line.strip()
                if line.startswith("event:"):
                    event_type = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_payload = line[len("data:"):].strip()

            if data_payload is None:
                continue
            obj = _safe_json(data_payload)
            if obj is None:
                continue

            if event_type == "message_start":
                try:
                    input_tokens = int(obj["message"]["usage"]["input_tokens"])
                except (KeyError, TypeError, ValueError):
                    pass
            elif event_type == "message_delta":
                try:
                    output_tokens = int(obj["usage"]["output_tokens"])
                except (KeyError, TypeError, ValueError):
                    pass

        if input_tokens is not None or output_tokens is not None:
            prompt = input_tokens or 0
            completion = output_tokens or 0
            return {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            }
        return None

    if proto == "sse_gemini":
        # Usage appears on every chunk but is complete on the final one.
        for chunk in reversed(chunks):
            payload = _extract_data_payload(chunk)
            if payload is None:
                continue
            obj = _safe_json(payload)
            if obj is None:
                continue
            meta = obj.get("usageMetadata")
            if isinstance(meta, dict):
                prompt = int(meta.get("promptTokenCount", 0))
                completion = int(meta.get("candidatesTokenCount", 0))
                return {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }
        return None

    if proto == "sse_cohere":
        for chunk in chunks:
            payload = _extract_data_payload(chunk)
            if payload is None:
                continue
            obj = _safe_json(payload)
            if obj is None:
                continue
            if obj.get("type") != "message-end":
                continue
            try:
                tokens = obj["delta"]["usage"]["tokens"]
                prompt = int(tokens.get("input_tokens", 0))
                completion = int(tokens.get("output_tokens", 0))
                return {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }
            except (KeyError, TypeError, ValueError):
                continue
        return None

    if proto == "ndjson":
        for chunk in reversed(chunks):
            stripped = chunk.strip()
            if not stripped:
                continue
            obj = _safe_json(stripped)
            if obj is None:
                continue
            if obj.get("done") is True:
                prompt = int(obj.get("prompt_eval_count", 0))
                completion = int(obj.get("eval_count", 0))
                return {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }
        return None

    return None
