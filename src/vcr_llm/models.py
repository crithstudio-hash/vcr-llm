from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CassetteMode(Enum):
    RECORD = "record"
    PLAYBACK = "playback"
    AUTO = "auto"


# ---------------------------------------------------------------------------
# Request / Response primitives
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class RequestData:
    """Captured outbound HTTP request."""

    method: str
    url: str
    body: dict[str, Any] | None = None
    headers_subset: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ResponseData:
    """Captured inbound HTTP response."""

    status: int
    body: dict[str, Any] | None = None
    headers_subset: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class UsageStats:
    """Mutable token-usage counters for a single turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class CassetteStats:
    """Aggregated stats across all cassette turns."""

    total_turns: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    providers: set[str] = field(default_factory=set)
    streaming_turns: int = 0


# ---------------------------------------------------------------------------
# Cassette entry
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CassetteEntry:
    """One recorded HTTP round-trip."""

    turn: int
    request: RequestData
    response: ResponseData
    provider: str = "unknown"
    stream_chunks: list[str] | None = None
    latency_ms: float = 0.0
    usage: UsageStats | None = None


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class MatchError(Exception):
    """Raised when a request cannot be matched to a cassette entry."""

    def __init__(
        self,
        turn: int,
        actual: RequestData,
        expected: RequestData | None = None,
    ) -> None:
        self.turn = turn
        self.expected = expected
        self.actual = actual
        if expected is None:
            msg = f"no more entries in cassette (turn {turn})"
        else:
            msg = f"request mismatch at turn {turn}"
        super().__init__(msg)


class CassetteExhausted(Exception):
    """Raised when playback tries to read past the end of the cassette."""


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

Normalizer = Callable[[dict[str, Any]], dict[str, Any]]


# ---------------------------------------------------------------------------
# JSONL serialization helpers
# ---------------------------------------------------------------------------

def entry_to_dict(entry: CassetteEntry) -> dict[str, Any]:
    """Convert a CassetteEntry to a JSON-serializable dict."""
    usage: dict[str, Any] | None = None
    if entry.usage is not None:
        usage = {
            "prompt_tokens": entry.usage.prompt_tokens,
            "completion_tokens": entry.usage.completion_tokens,
            "total_tokens": entry.usage.total_tokens,
        }
    return {
        "turn": entry.turn,
        "provider": entry.provider,
        "request": {
            "method": entry.request.method,
            "url": entry.request.url,
            "body": entry.request.body,
            "headers_subset": entry.request.headers_subset,
        },
        "response": {
            "status": entry.response.status,
            "body": entry.response.body,
            "headers_subset": entry.response.headers_subset,
        },
        "stream_chunks": entry.stream_chunks,
        "latency_ms": entry.latency_ms,
        "usage": usage,
    }


def entry_from_dict(data: dict[str, Any]) -> CassetteEntry:
    """Reconstruct a CassetteEntry from a dict loaded from JSONL."""
    raw_req = data["request"]
    request = RequestData(
        method=raw_req["method"],
        url=raw_req["url"],
        body=raw_req.get("body"),
        headers_subset=raw_req.get("headers_subset") or {},
    )

    raw_res = data["response"]
    response = ResponseData(
        status=raw_res["status"],
        body=raw_res.get("body"),
        headers_subset=raw_res.get("headers_subset") or {},
    )

    usage: UsageStats | None = None
    raw_usage = data.get("usage")
    if raw_usage is not None:
        usage = UsageStats(
            prompt_tokens=raw_usage.get("prompt_tokens", 0),
            completion_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
        )

    return CassetteEntry(
        turn=data["turn"],
        provider=data.get("provider", "unknown"),
        request=request,
        response=response,
        stream_chunks=data.get("stream_chunks"),
        latency_ms=data.get("latency_ms", 0.0),
        usage=usage,
    )
