"""Core Cassette class for vcr-llm.

Records and replays LLM API conversations.  Works as both a synchronous and
asynchronous context manager against any httpx or requests-based LLM SDK.

Typical usage::

    # Record once
    with Cassette("fixtures/chat.jsonl") as c:
        response = openai_client.chat.completions.create(...)

    # Replay deterministically (no network, no API key needed)
    with Cassette("fixtures/chat.jsonl") as c:
        response = openai_client.chat.completions.create(...)
    assert c.total_tokens > 0

Python 3.10+, stdlib-only (json, threading, pathlib).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .models import (
    CassetteEntry,
    CassetteMode,
    CassetteStats,
    CassetteExhausted,
    MatchError,
    Normalizer,
    RequestData,
    ResponseData,
    UsageStats,
    entry_from_dict,
    entry_to_dict,
)
from .normalizer import bodies_match
from .providers import extract_streaming_usage, extract_usage
from .stream import parse_sse_content, parse_sse_usage
from .transport import TransportPatcher


class Cassette:
    """Record or replay LLM API conversations.

    Intercepts all outbound HTTP traffic from httpx and requests, storing
    each request/response pair to a JSONL file on the first run and serving
    those stored responses on subsequent runs without hitting the network.

    Works as both a sync (``with``) and async (``async with``) context
    manager.

    Args:
        path: Path to the JSONL cassette file.  Created on first use; read on
            subsequent uses when *mode* is ``AUTO`` or ``PLAYBACK``.
        mode: Recording mode.  One of :class:`~vcr_llm.models.CassetteMode`
            or its string equivalents ``"record"``, ``"playback"``, ``"auto"``.
            Defaults to ``AUTO`` (playback if file exists, record otherwise).
        simulate_latency: When ``True``, future streaming-replay helpers will
            insert artificial per-chunk delays.  Currently stored as metadata;
            full replay delay is planned for a later release.
        strict_matching: When ``True``, raise :class:`~vcr_llm.models.MatchError`
            if the incoming request body does not match the recorded one at the
            same cursor position.  When ``False`` (default), requests are
            served in order without body comparison.
        custom_normalizers: Optional list of callables applied during request
            body normalization before strict-matching comparison.  Each
            callable receives a ``dict`` and must return a ``dict``.
        strip_fields: Additional top-level field names to strip from request
            bodies before strict-matching comparison.  Combined with the
            default set defined in ``normalizer.py``.

    Attributes:
        _path: Resolved ``Path`` to the cassette file.
        _mode: The requested :class:`~vcr_llm.models.CassetteMode`.
        _simulate_latency: Whether to simulate streaming latency on replay.
        _strict_matching: Whether to enforce request body matching.
        _custom_normalizers: User-supplied normalization callables.
        _strip_fields: Additional fields to strip before body comparison.
        _entries: Accumulated :class:`~vcr_llm.models.CassetteEntry` objects.
        _playback_cursor: Index of the next entry to serve during playback.
        _lock: ``threading.Lock`` protecting ``_entries`` and
            ``_playback_cursor`` for thread-safe concurrent use.
        _patcher: The active :class:`~vcr_llm.transport.TransportPatcher`, or
            ``None`` when the cassette is not running.
        _active: ``True`` while the cassette context manager is entered.
        _resolved_mode: The effective mode after ``AUTO`` resolution; ``None``
            before :meth:`_start` is called.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        mode: CassetteMode | str = CassetteMode.AUTO,
        simulate_latency: bool = False,
        strict_matching: bool = False,
        custom_normalizers: list[Normalizer] | None = None,
        strip_fields: set[str] | None = None,
    ) -> None:
        self._path = Path(path)
        self._mode = CassetteMode(mode) if isinstance(mode, str) else mode
        self._simulate_latency = simulate_latency
        self._strict_matching = strict_matching
        self._custom_normalizers: list[Normalizer] = custom_normalizers or []
        self._strip_fields = strip_fields

        # Runtime state
        self._entries: list[CassetteEntry] = []
        self._playback_cursor: int = 0
        self._lock = threading.Lock()
        self._patcher: TransportPatcher | None = None
        self._active: bool = False
        self._resolved_mode: CassetteMode | None = None

    # ------------------------------------------------------------------
    # Context manager protocol (sync and async)
    # ------------------------------------------------------------------

    def __enter__(self) -> Cassette:
        """Enter sync context manager; install transport intercept.

        Returns:
            This :class:`Cassette` instance.
        """
        self._start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit sync context manager; uninstall transport and persist entries."""
        self._stop()

    async def __aenter__(self) -> Cassette:
        """Enter async context manager; install transport intercept.

        Returns:
            This :class:`Cassette` instance.
        """
        self._start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Exit async context manager; uninstall transport and persist entries."""
        self._stop()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _start(self) -> None:
        """Resolve mode, load entries, install transport patcher.

        Raises:
            RuntimeError: If the cassette is already active.
        """
        if self._active:
            raise RuntimeError("Cassette is already active.")

        # Resolve AUTO → PLAYBACK or RECORD
        if self._mode is CassetteMode.AUTO:
            if self._path.exists() and self._path.stat().st_size > 0:
                self._resolved_mode = CassetteMode.PLAYBACK
            else:
                self._resolved_mode = CassetteMode.RECORD
        else:
            self._resolved_mode = self._mode

        # Load entries for playback
        if self._resolved_mode is CassetteMode.PLAYBACK:
            self._load()

        # Install transport intercept
        self._patcher = TransportPatcher(
            on_request=self._on_request,
            on_response=self._on_response,
        )
        self._patcher.install()
        self._active = True

    def _stop(self) -> None:
        """Uninstall transport patcher and persist recorded entries.

        Safe to call when already inactive — subsequent calls are no-ops.
        """
        if not self._active:
            return

        if self._patcher is not None:
            self._patcher.uninstall()
            self._patcher = None

        if self._resolved_mode is CassetteMode.RECORD:
            self._save()

        self._active = False

    # ------------------------------------------------------------------
    # Transport callbacks
    # ------------------------------------------------------------------

    def _on_request(self, request_data: RequestData, provider: str) -> ResponseData | None:
        """Called by :class:`~vcr_llm.transport.TransportPatcher` for each request.

        In RECORD mode returns ``None`` so the real HTTP call proceeds.
        In PLAYBACK mode returns the stored :class:`~vcr_llm.models.ResponseData`
        for the next cassette entry, reconstructing a response body from stream
        chunks when the original response was streaming.

        Args:
            request_data: Normalised data describing the outbound request.
            provider: Detected provider name (e.g. ``"openai"``).

        Returns:
            A :class:`~vcr_llm.models.ResponseData` to short-circuit the real
            call (playback), or ``None`` to let the request through (record).

        Raises:
            CassetteExhausted: When playback runs out of recorded entries.
            MatchError: When *strict_matching* is ``True`` and the incoming
                request body does not match the recorded one.
        """
        if self._resolved_mode is not CassetteMode.PLAYBACK:
            return None

        with self._lock:
            if self._playback_cursor >= len(self._entries):
                raise CassetteExhausted(
                    f"Cassette exhausted: no entry at turn {self._playback_cursor} "
                    f"(cassette has {len(self._entries)} turn(s))."
                )
            entry = self._entries[self._playback_cursor]
            if self._strict_matching:
                if not bodies_match(
                    entry.request.body,
                    request_data.body,
                    strip_fields=self._strip_fields,
                    custom_normalizers=self._custom_normalizers if self._custom_normalizers else None,
                ):
                    raise MatchError(entry.turn, request_data, entry.request)
            self._playback_cursor += 1

        # When the recorded response was streaming (body is None but chunks
        # are present), reconstruct a non-streaming response body so the
        # transport can always serve a plain JSON response.  This covers
        # v0.1.0's requirement for deterministic test fixtures; full streaming
        # replay (preserving SSE frame boundaries) is planned for a later
        # release.
        if entry.response.body is None and entry.stream_chunks:
            return self._reconstruct_from_stream(entry)

        return entry.response

    def _on_response(
        self,
        request_data: RequestData,
        response_data: ResponseData,
        stream_chunks: list[str] | None,
        latency_ms: float,
        provider: str,
    ) -> None:
        """Called by :class:`~vcr_llm.transport.TransportPatcher` after a real response.

        Extracts token-usage statistics and appends a new
        :class:`~vcr_llm.models.CassetteEntry` to ``_entries``.

        Args:
            request_data: Normalised outbound request.
            response_data: Captured inbound response (body may be ``None`` for
                streaming responses; ``stream_chunks`` carries the raw frames).
            stream_chunks: Raw SSE / NDJSON frames for streaming responses, or
                ``None`` for non-streaming responses.
            latency_ms: Round-trip time in milliseconds.
            provider: Detected provider name.
        """
        usage: UsageStats | None = None

        if stream_chunks:
            usage_dict = extract_streaming_usage(stream_chunks, provider)
        elif response_data.body:
            usage_dict = extract_usage(response_data.body, provider)
        else:
            usage_dict = None

        if usage_dict:
            usage = UsageStats(
                prompt_tokens=usage_dict.get("prompt_tokens", 0),
                completion_tokens=usage_dict.get("completion_tokens", 0),
                total_tokens=usage_dict.get("total_tokens", 0),
            )

        with self._lock:
            turn = len(self._entries)
            entry = CassetteEntry(
                turn=turn,
                provider=provider,
                request=request_data,
                response=response_data,
                stream_chunks=stream_chunks,
                latency_ms=latency_ms,
                usage=usage,
            )
            self._entries.append(entry)

    # ------------------------------------------------------------------
    # Streaming reconstruction helper
    # ------------------------------------------------------------------

    def _reconstruct_from_stream(self, entry: CassetteEntry) -> ResponseData:
        """Build a non-streaming :class:`~vcr_llm.models.ResponseData` from SSE chunks.

        Concatenates all assistant text deltas from *entry.stream_chunks* into
        a minimal response body that any OpenAI-compatible SDK can consume.
        Also attaches usage data when available.

        This approach provides complete response data without requiring the
        transport layer to understand streaming semantics, keeping
        :class:`~vcr_llm.transport.TransportPatcher` decoupled from cassette
        internals.

        Args:
            entry: The cassette entry whose ``stream_chunks`` will be parsed.

        Returns:
            A reconstructed :class:`~vcr_llm.models.ResponseData` with a
            synthesised ``body`` dict.
        """
        chunks: list[str] = entry.stream_chunks  # type: ignore[assignment]  # checked by caller

        content = parse_sse_content(chunks)
        reconstructed_body: dict[str, Any] = {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ]
        }

        usage_data = parse_sse_usage(chunks)
        if usage_data:
            reconstructed_body["usage"] = usage_data

        return ResponseData(
            status=entry.response.status,
            body=reconstructed_body,
            headers_subset=entry.response.headers_subset,
        )

    # ------------------------------------------------------------------
    # JSONL I/O
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Deserialise entries from the JSONL cassette file.

        Each non-empty line is parsed as a JSON object and converted to a
        :class:`~vcr_llm.models.CassetteEntry` via
        :func:`~vcr_llm.models.entry_from_dict`.

        Raises:
            FileNotFoundError: When the cassette file does not exist.
            json.JSONDecodeError: When a line contains malformed JSON.
        """
        self._entries = []
        with open(self._path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    self._entries.append(entry_from_dict(data))

    def _save(self) -> None:
        """Serialise all recorded entries to the JSONL cassette file.

        Creates parent directories if they do not already exist.  Each entry
        is written as a single UTF-8 JSON line so the file is git-diff-friendly
        and human-readable.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(json.dumps(entry_to_dict(entry), ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Assertion properties
    # ------------------------------------------------------------------

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed across all recorded turns.

        Returns:
            Sum of :attr:`~vcr_llm.models.UsageStats.total_tokens` for every
            entry that has usage data.
        """
        return sum(e.usage.total_tokens for e in self._entries if e.usage)

    @property
    def prompt_tokens(self) -> int:
        """Total prompt (input) tokens across all recorded turns.

        Returns:
            Sum of :attr:`~vcr_llm.models.UsageStats.prompt_tokens` for every
            entry that has usage data.
        """
        return sum(e.usage.prompt_tokens for e in self._entries if e.usage)

    @property
    def completion_tokens(self) -> int:
        """Total completion (output) tokens across all recorded turns.

        Returns:
            Sum of :attr:`~vcr_llm.models.UsageStats.completion_tokens` for
            every entry that has usage data.
        """
        return sum(e.usage.completion_tokens for e in self._entries if e.usage)

    @property
    def total_latency_ms(self) -> float:
        """Total wall-clock latency summed across all recorded turns.

        Returns:
            Sum of :attr:`~vcr_llm.models.CassetteEntry.latency_ms` in
            milliseconds.
        """
        return sum(e.latency_ms for e in self._entries)

    @property
    def turns(self) -> int:
        """Number of recorded request/response pairs.

        Returns:
            Length of the ``_entries`` list.
        """
        return len(self._entries)

    @property
    def stats(self) -> CassetteStats:
        """Aggregated statistics for the entire cassette.

        Returns:
            A freshly computed :class:`~vcr_llm.models.CassetteStats`
            dataclass.
        """
        result = CassetteStats()
        result.total_turns = len(self._entries)
        for entry in self._entries:
            if entry.usage:
                result.total_prompt_tokens += entry.usage.prompt_tokens
                result.total_completion_tokens += entry.usage.completion_tokens
                result.total_tokens += entry.usage.total_tokens
            result.total_latency_ms += entry.latency_ms
            result.providers.add(entry.provider)
            if entry.stream_chunks:
                result.streaming_turns += 1
        return result

    @property
    def entries(self) -> list[CassetteEntry]:
        """Snapshot of all cassette entries.

        Returns a shallow copy so callers cannot mutate the internal list.

        Returns:
            Copy of ``_entries``.
        """
        return list(self._entries)

    # ------------------------------------------------------------------
    # Manual recording API (Layer 2 — for non-HTTP providers)
    # ------------------------------------------------------------------

    def record_turn(
        self,
        request: dict[str, Any] | RequestData,
        response: dict[str, Any] | ResponseData,
        *,
        provider: str = "custom",
        stream_chunks: list[str] | None = None,
        latency_ms: float = 0.0,
        usage: dict[str, int] | UsageStats | None = None,
    ) -> None:
        """Manually record a turn for non-HTTP providers (vLLM, llama.cpp, etc.).

        Use this method when the provider does not use httpx or requests and
        therefore cannot be intercepted by
        :class:`~vcr_llm.transport.TransportPatcher`.  The cassette must be
        active (i.e. entered via the context manager) or used in a standalone
        record session.

        Args:
            request: Raw request body dict, or a pre-built
                :class:`~vcr_llm.models.RequestData`.  When a ``dict`` is
                provided it is wrapped with method ``"POST"`` and URL
                ``"manual://custom"``.
            response: Raw response body dict, or a pre-built
                :class:`~vcr_llm.models.ResponseData`.  When a ``dict`` is
                provided it is wrapped with status ``200``.
            provider: Human-readable provider label stored in the entry.
                Defaults to ``"custom"``.
            stream_chunks: Optional list of SSE / NDJSON chunks to store
                alongside the response for later streaming replay.
            latency_ms: Optional round-trip time in milliseconds.
            usage: Token-usage counters.  Accepts a plain ``dict`` with keys
                ``"prompt_tokens"``, ``"completion_tokens"``, and
                ``"total_tokens"``, or a pre-built
                :class:`~vcr_llm.models.UsageStats`.
        """
        if isinstance(request, dict):
            request = RequestData(method="POST", url="manual://custom", body=request)
        if isinstance(response, dict):
            response = ResponseData(status=200, body=response)
        if isinstance(usage, dict):
            usage = UsageStats(**usage)

        with self._lock:
            turn = len(self._entries)
            entry = CassetteEntry(
                turn=turn,
                provider=provider,
                request=request,
                response=response,
                stream_chunks=stream_chunks,
                latency_ms=latency_ms,
                usage=usage,
            )
            self._entries.append(entry)

    def next_response(
        self,
        request: dict[str, Any] | RequestData | None = None,
    ) -> dict[str, Any] | None:
        """Return the next recorded response body for non-HTTP playback.

        Advances the playback cursor by one.  The *request* argument is
        accepted for API symmetry with :meth:`record_turn` but is not used
        for matching (use *strict_matching* on the constructor for that).

        Args:
            request: Ignored; present for call-site symmetry only.

        Returns:
            The ``body`` dict of the next :class:`~vcr_llm.models.ResponseData`,
            or ``None`` when the entry has no body.

        Raises:
            CassetteExhausted: When the cursor has reached the end of the
                cassette.
        """
        with self._lock:
            if self._playback_cursor >= len(self._entries):
                raise CassetteExhausted(
                    f"Cassette exhausted: no entry at turn {self._playback_cursor} "
                    f"(cassette has {len(self._entries)} turn(s))."
                )
            entry = self._entries[self._playback_cursor]
            self._playback_cursor += 1

        return entry.response.body
