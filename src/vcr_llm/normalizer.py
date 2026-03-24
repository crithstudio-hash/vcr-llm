"""Request body and header normalization for vcr-llm.

Before comparing a recorded request body with an incoming one, both are
normalized to strip non-deterministic fields and stabilize key ordering.
This module is stdlib-only (copy, json) and requires Python 3.10+.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fields to remove entirely before matching.
_DEFAULT_STRIP_FIELDS: frozenset[str] = frozenset(
    {
        "timestamp",
        "seed",
        "stream_options",
        "logprobs",
        "user",          # OpenAI user-tracking field
        "random_seed",   # Mistral
        "safe_prompt",   # Mistral
        "keep_alive",    # Ollama
    }
)

# Numeric fields that are rounded to 2 decimal places instead of removed.
_FLOAT_PRECISION_FIELDS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
    }
)

# Header names (lowercase) that must never be stored or compared.
_STRIP_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "x-request-id",
        "x-stainless-retry-count",
        "x-stainless-arch",
        "x-stainless-os",
        "x-stainless-package-version",
        "x-stainless-runtime",
        "x-stainless-runtime-version",
        "x-stainless-lang",
        "user-agent",
        "cookie",
        "set-cookie",
    }
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _deep_sort_keys(obj: Any) -> Any:
    """Return *obj* with all dict keys recursively sorted.

    Lists are left in their original order because message sequence is
    semantically meaningful in LLM request bodies.

    Args:
        obj: Any Python object produced by ``json.loads``.

    Returns:
        A new object of the same shape with every dict's keys sorted.
    """
    if isinstance(obj, dict):
        return {k: _deep_sort_keys(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [_deep_sort_keys(item) for item in obj]
    return obj


def _round_floats(body: dict[str, Any]) -> None:
    """Round float-precision fields in *body* to 2 decimal places in-place.

    Only top-level keys listed in ``_FLOAT_PRECISION_FIELDS`` are affected.

    Args:
        body: Mutable request body dict (already deep-copied).
    """
    for field in _FLOAT_PRECISION_FIELDS:
        if field in body and isinstance(body[field], (int, float)):
            body[field] = round(float(body[field]), 2)


def _sort_tools(body: dict[str, Any]) -> None:
    """Sort ``tools`` / ``functions`` arrays by their ``name`` key in-place.

    Sorting is stable so tools that share a name preserve relative order.
    Entries without a ``name`` key are sorted to the end.

    Args:
        body: Mutable request body dict (already deep-copied).
    """
    for array_key in ("tools", "functions"):
        if array_key in body and isinstance(body[array_key], list):
            body[array_key] = sorted(
                body[array_key],
                key=lambda entry: (
                    entry.get("name", "") if isinstance(entry, dict) else ""
                ),
            )


def _sort_message_dicts(body: dict[str, Any]) -> None:
    """Sort keys within each message dict for stable JSON comparison.

    The ORDER of the ``messages`` list is preserved; only the internal
    key ordering within each message object is normalised.

    Args:
        body: Mutable request body dict (already deep-copied).
    """
    if "messages" not in body or not isinstance(body["messages"], list):
        return
    body["messages"] = [
        dict(sorted(msg.items())) if isinstance(msg, dict) else msg
        for msg in body["messages"]
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def normalize_request_body(
    body: dict[str, Any] | None,
    *,
    strip_fields: frozenset[str] | set[str] | None = None,
    custom_normalizers: list[Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Return a normalized copy of *body* suitable for cassette comparison.

    Normalization steps (applied in order):

    1. Deep-copy to avoid mutating the caller's data.
    2. Strip non-deterministic fields (``_DEFAULT_STRIP_FIELDS`` union
       *strip_fields*).
    3. Round float-precision fields to 2 decimal places.
    4. Sort ``tools`` / ``functions`` arrays by ``name``.
    5. Preserve ``messages`` list order; sort keys within each message dict.
    6. Apply each callable in *custom_normalizers* in sequence.

    Args:
        body: Raw request body dict, or ``None``.
        strip_fields: Additional field names to remove before comparison.
            Combined with ``_DEFAULT_STRIP_FIELDS``; does not replace it.
        custom_normalizers: Optional list of callables, each receiving the
            partially-normalised dict and returning a modified dict.  Applied
            after all built-in normalization steps.

    Returns:
        Normalised dict.  Returns ``{}`` when *body* is ``None`` or empty.
    """
    if not body:
        return {}

    normalized: dict[str, Any] = copy.deepcopy(body)

    # Step 1 – strip non-deterministic fields
    fields_to_strip = _DEFAULT_STRIP_FIELDS
    if strip_fields:
        fields_to_strip = fields_to_strip | frozenset(strip_fields)
    for field in fields_to_strip:
        normalized.pop(field, None)

    # Step 2 – round floats
    _round_floats(normalized)

    # Step 3 – sort tools / functions by name
    _sort_tools(normalized)

    # Step 4 – preserve message order; sort keys within each message dict
    _sort_message_dicts(normalized)

    # Step 5 – custom normalizers
    if custom_normalizers:
        for fn in custom_normalizers:
            normalized = fn(normalized)

    return normalized


def normalize_headers(
    headers: dict[str, str] | None,
) -> dict[str, str]:
    """Return a filtered copy of *headers* with secrets and SDK metadata removed.

    All header names are lowercased before filtering so comparisons are
    case-insensitive regardless of the originating SDK.

    Args:
        headers: Raw request or response headers dict, or ``None``.

    Returns:
        Filtered dict with sensitive headers removed.  Returns ``{}`` when
        *headers* is ``None`` or empty.
    """
    if not headers:
        return {}

    return {
        key.lower(): value
        for key, value in headers.items()
        if key.lower() not in _STRIP_HEADERS
    }


def bodies_match(
    recorded: dict[str, Any] | None,
    incoming: dict[str, Any] | None,
    *,
    strip_fields: frozenset[str] | set[str] | None = None,
    custom_normalizers: list[Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> bool:
    """Return ``True`` when *recorded* and *incoming* normalize to the same body.

    Both bodies are independently normalized via :func:`normalize_request_body`
    and then compared by serializing to JSON with sorted keys so that
    incidental dict-ordering differences do not cause false mismatches.

    Args:
        recorded: Body stored in the cassette, or ``None``.
        incoming: Body from the live request being matched, or ``None``.
        strip_fields: Forwarded to :func:`normalize_request_body`.
        custom_normalizers: Forwarded to :func:`normalize_request_body`.

    Returns:
        ``True`` if both bodies are equivalent after normalization.
    """
    norm_kwargs: dict[str, Any] = {
        "strip_fields": strip_fields,
        "custom_normalizers": custom_normalizers,
    }

    norm_recorded = normalize_request_body(recorded, **norm_kwargs)
    norm_incoming = normalize_request_body(incoming, **norm_kwargs)

    canonical_recorded = json.dumps(_deep_sort_keys(norm_recorded), sort_keys=True)
    canonical_incoming = json.dumps(_deep_sort_keys(norm_incoming), sort_keys=True)

    return canonical_recorded == canonical_incoming
