from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Iterator

from .models import RequestData, ResponseData
from .providers import detect_provider as _detect_provider

# ---------------------------------------------------------------------------
# Optional dependency detection
# ---------------------------------------------------------------------------

try:
    import httpx as _httpx

    _HAS_HTTPX = True
except ImportError:
    _httpx = None  # type: ignore[assignment]
    _HAS_HTTPX = False

try:
    import requests as _requests

    _HAS_REQUESTS = True
except ImportError:
    _requests = None  # type: ignore[assignment]
    _HAS_REQUESTS = False

# ---------------------------------------------------------------------------
# Callback type aliases
# ---------------------------------------------------------------------------

# (request, provider) -> recorded ResponseData or None (None means record mode)
OnRequest = Callable[[RequestData, str], ResponseData | None]

# (request, response, chunks, latency_ms, provider) -> None
OnResponse = Callable[[RequestData, ResponseData, list[str] | None, float, str], None]

# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------

_HEADERS_TO_KEEP = frozenset({"content-type", "x-request-id", "x-ratelimit-remaining-requests"})


def _filter_headers(headers: Any) -> dict[str, str]:
    """Return a subset of headers safe to record (no auth tokens).

    Args:
        headers: Any mapping of header name -> value.

    Returns:
        Filtered dict with only non-sensitive diagnostic headers.
    """
    result: dict[str, str] = {}
    for k, v in dict(headers).items():
        if k.lower() in _HEADERS_TO_KEEP:
            result[k.lower()] = str(v)
    return result


# ---------------------------------------------------------------------------
# httpx helpers
# ---------------------------------------------------------------------------


def _extract_httpx_request(request: Any) -> RequestData:
    """Build a RequestData from an httpx.Request.

    Args:
        request: An ``httpx.Request`` instance.

    Returns:
        Populated :class:`RequestData`.
    """
    body: dict[str, Any] | None = None
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = json.loads(request.content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
    return RequestData(
        method=request.method.upper(),
        url=str(request.url),
        body=body,
        headers_subset=_filter_headers(request.headers),
    )


def _extract_httpx_response(response: Any) -> ResponseData:
    """Build a ResponseData from a fully-read httpx.Response.

    Args:
        response: An ``httpx.Response`` instance (content already loaded).

    Returns:
        Populated :class:`ResponseData`.
    """
    body: dict[str, Any] | None = None
    content_type = response.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = json.loads(response.content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
    return ResponseData(
        status=response.status_code,
        body=body,
        headers_subset=_filter_headers(response.headers),
    )


def _tee_httpx_stream(response: Any) -> tuple[list[str], ResponseData]:
    """Drain an httpx streaming response, buffer all SSE chunks, then re-attach.

    The original ``response`` object's internal stream is replaced with a new
    iterator over the buffered bytes so the caller can still consume it normally.

    Args:
        response: A streaming ``httpx.Response`` (not yet read).

    Returns:
        ``(sse_chunks, response_data)`` where ``sse_chunks`` is the list of raw
        SSE text lines and ``response_data`` captures status / headers (body is
        ``None`` for streams).
    """
    raw_chunks: list[bytes] = []
    for chunk in response.iter_bytes():
        raw_chunks.append(chunk)

    # Re-attach buffered data so the caller can still consume the response via
    # streaming iteration, and set _content so non-streaming .content access
    # also works.  Do NOT touch _stream_consumed — it does not exist in modern
    # httpx and setting it causes AttributeError on some versions.
    response.stream = _ReplayByteStream(raw_chunks)
    response._content = b"".join(raw_chunks)  # noqa: SLF001

    sse_chunks: list[str] = []
    for chunk in raw_chunks:
        try:
            sse_chunks.append(chunk.decode("utf-8"))
        except UnicodeDecodeError:
            sse_chunks.append(chunk.decode("latin-1"))

    response_data = ResponseData(
        status=response.status_code,
        body=None,
        headers_subset=_filter_headers(response.headers),
    )
    return sse_chunks, response_data


async def _tee_httpx_stream_async(response: Any) -> tuple[list[str], ResponseData]:
    """Async variant of :func:`_tee_httpx_stream`.

    Args:
        response: A streaming ``httpx.Response`` used from an async client.

    Returns:
        ``(sse_chunks, response_data)`` — same semantics as the sync version.
    """
    raw_chunks: list[bytes] = []
    async for chunk in response.aiter_bytes():
        raw_chunks.append(chunk)

    response.stream = _AsyncReplayByteStream(raw_chunks)
    response._content = b"".join(raw_chunks)  # noqa: SLF001

    sse_chunks: list[str] = []
    for chunk in raw_chunks:
        try:
            sse_chunks.append(chunk.decode("utf-8"))
        except UnicodeDecodeError:
            sse_chunks.append(chunk.decode("latin-1"))

    response_data = ResponseData(
        status=response.status_code,
        body=None,
        headers_subset=_filter_headers(response.headers),
    )
    return sse_chunks, response_data


def _build_httpx_response(
    request: Any,
    response_data: ResponseData,
    stream: bool,
    chunks: list[str] | None = None,
) -> Any:
    """Construct a synthetic httpx.Response for playback.

    Args:
        request: The original ``httpx.Request`` (attached to the response).
        response_data: Recorded response metadata and body.
        stream: Whether the original call used ``stream=True``.
        chunks: Recorded SSE chunks; required when ``stream=True``.

    Returns:
        An ``httpx.Response`` ready to hand back to the caller.
    """
    headers = {**response_data.headers_subset}

    if stream and chunks is not None:
        if "content-type" not in headers:
            headers["content-type"] = "text/event-stream"
        raw_chunks = [c.encode("utf-8") for c in chunks]
        return _httpx.Response(
            status_code=response_data.status,
            headers=headers,
            stream=_ReplayByteStream(raw_chunks),
            request=request,
        )

    # Non-streaming
    if "content-type" not in headers:
        headers["content-type"] = "application/json"
    body_bytes = json.dumps(response_data.body).encode("utf-8") if response_data.body is not None else b"{}"
    return _httpx.Response(
        status_code=response_data.status,
        headers=headers,
        content=body_bytes,
        request=request,
    )


# ---------------------------------------------------------------------------
# httpx byte-stream helpers for playback
# ---------------------------------------------------------------------------


class _ReplayByteStream:
    """Sync byte stream for httpx playback; implements httpx.SyncByteStream."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks

    def read(self) -> bytes:
        """Return all buffered bytes as a single bytes object."""
        return b"".join(self._chunks)

    def close(self) -> None:
        pass


class _AsyncReplayByteStream:
    """Async byte stream for httpx playback; implements httpx.AsyncByteStream."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> Any:
        for chunk in self._chunks:
            yield chunk

    async def aread(self) -> bytes:
        """Return all buffered bytes as a single bytes object."""
        return b"".join(self._chunks)

    async def aclose(self) -> None:
        pass


# ---------------------------------------------------------------------------
# requests helpers
# ---------------------------------------------------------------------------


def _extract_requests_request(prepared: Any) -> RequestData:
    """Build a RequestData from a requests.PreparedRequest.

    Args:
        prepared: A ``requests.PreparedRequest`` instance.

    Returns:
        Populated :class:`RequestData`.
    """
    body: dict[str, Any] | None = None
    content_type = (prepared.headers or {}).get("Content-Type", "")
    if "application/json" in content_type and prepared.body is not None:
        raw = prepared.body
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            body = None
    return RequestData(
        method=(prepared.method or "GET").upper(),
        url=prepared.url or "",
        body=body,
        headers_subset=_filter_headers(prepared.headers or {}),
    )


def _extract_requests_response(response: Any) -> ResponseData:
    """Build a ResponseData from a requests.Response.

    Args:
        response: A ``requests.Response`` instance.

    Returns:
        Populated :class:`ResponseData`.
    """
    body: dict[str, Any] | None = None
    content_type = response.headers.get("Content-Type", "")
    if "application/json" in content_type:
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError):
            body = None
    return ResponseData(
        status=response.status_code,
        body=body,
        headers_subset=_filter_headers(response.headers),
    )


def _tee_requests_stream(response: Any) -> tuple[list[str], ResponseData]:
    """Drain a streaming requests.Response, buffer chunks, re-attach for caller.

    Args:
        response: A streaming ``requests.Response``.

    Returns:
        ``(sse_chunks, response_data)`` — same semantics as the httpx variant.
    """
    raw_chunks: list[bytes] = []
    for chunk in response.iter_content(chunk_size=None):
        if chunk:
            raw_chunks.append(chunk)

    # Re-attach so the caller can still iterate.
    import io

    response.raw = io.BytesIO(b"".join(raw_chunks))

    sse_chunks: list[str] = []
    for chunk in raw_chunks:
        try:
            sse_chunks.append(chunk.decode("utf-8"))
        except UnicodeDecodeError:
            sse_chunks.append(chunk.decode("latin-1"))

    response_data = ResponseData(
        status=response.status_code,
        body=None,
        headers_subset=_filter_headers(response.headers),
    )
    return sse_chunks, response_data


def _build_requests_response(
    response_data: ResponseData,
    stream: bool,
    chunks: list[str] | None = None,
) -> Any:
    """Construct a synthetic requests.Response for playback.

    Args:
        response_data: Recorded response metadata and body.
        stream: Whether the original call was a streaming request.
        chunks: Recorded SSE chunks; used when ``stream=True``.

    Returns:
        A ``requests.Response`` ready to hand back to the caller.
    """
    import io

    resp = _requests.Response()
    resp.status_code = response_data.status
    resp.headers.update(response_data.headers_subset)

    if stream and chunks is not None:
        combined = "".join(chunks).encode("utf-8")
        resp.raw = io.BytesIO(combined)
        resp.headers.setdefault("content-type", "text/event-stream")
    else:
        body_bytes = (
            json.dumps(response_data.body).encode("utf-8")
            if response_data.body is not None
            else b"{}"
        )
        resp._content = body_bytes  # noqa: SLF001
        resp.headers.setdefault("content-type", "application/json")
        resp.encoding = "utf-8"

    return resp


# ---------------------------------------------------------------------------
# TransportPatcher
# ---------------------------------------------------------------------------


class TransportPatcher:
    """Monkey-patches httpx and requests to intercept all LLM API traffic.

    Usage::

        patcher = TransportPatcher(on_request=cassette.on_request,
                                   on_response=cassette.on_response)
        patcher.install()
        try:
            ...
        finally:
            patcher.uninstall()

    Or use as a context manager via the Cassette class — TransportPatcher
    itself does not implement ``__enter__``/``__exit__`` to keep concerns
    separated.

    Nested cassettes are supported: each ``install()`` pushes the current
    patched methods onto a class-level stack; each ``uninstall()`` pops the
    previous methods and restores them, so the outermost original is always
    correctly recovered.

    Args:
        on_request: Called for every outbound request.  Must return a
            :class:`ResponseData` to short-circuit (playback), or ``None``
            to let the real request through (record).
        on_response: Called after a real response is received (record mode
            only) so the cassette can persist the interaction.
    """

    # Class-level stack so nested patchers restore the right originals.
    _stack: list[dict[str, Any]] = []
    _class_lock: threading.Lock = threading.Lock()

    def __init__(self, on_request: OnRequest, on_response: OnResponse) -> None:
        self._on_request = on_request
        self._on_response = on_response
        self._frame: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._installed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def install(self) -> None:
        """Monkey-patch httpx and/or requests.

        Safe to call multiple times — subsequent calls are no-ops.

        Raises:
            RuntimeError: If neither httpx nor requests is importable.
        """
        with self._lock:
            if self._installed:
                return
            if not _HAS_HTTPX and not _HAS_REQUESTS:
                raise RuntimeError(
                    "vcr-llm requires at least one of httpx or requests to be installed."
                )
            with TransportPatcher._class_lock:
                if _HAS_HTTPX:
                    self._install_httpx()
                if _HAS_REQUESTS:
                    self._install_requests()
                TransportPatcher._stack.append(self._frame)
            self._installed = True

    def uninstall(self) -> None:
        """Restore all original transport methods.

        Safe to call multiple times — subsequent calls are no-ops.
        """
        with self._lock:
            if not self._installed:
                return
            with TransportPatcher._class_lock:
                if TransportPatcher._stack and TransportPatcher._stack[-1] is self._frame:
                    TransportPatcher._stack.pop()
                if _HAS_HTTPX:
                    self._uninstall_httpx()
                if _HAS_REQUESTS:
                    self._uninstall_requests()
                self._frame.clear()
            self._installed = False

    # ------------------------------------------------------------------
    # httpx installation
    # ------------------------------------------------------------------

    def _install_httpx(self) -> None:
        patcher = self

        # ---- sync ----
        original_sync_send = _httpx.Client.send
        self._frame["httpx.Client.send"] = original_sync_send

        def _patched_httpx_send(
            self_client: Any,
            request: Any,
            *,
            stream: bool = False,
            **kwargs: Any,
        ) -> Any:
            request_data = _extract_httpx_request(request)
            provider = _detect_provider(str(request.url)).name

            # Playback branch
            response_data = patcher._on_request(request_data, provider)
            if response_data is not None:
                return _build_httpx_response(
                    request,
                    response_data,
                    stream,
                    chunks=None,  # non-streaming playback default
                )

            # Record branch — call through to the real transport
            start = time.perf_counter()
            real_response: Any = original_sync_send(
                self_client, request, stream=stream, **kwargs
            )
            latency_ms = (time.perf_counter() - start) * 1000.0

            if stream:
                captured_chunks, captured_response_data = _tee_httpx_stream(real_response)
                patcher._on_response(
                    request_data, captured_response_data, captured_chunks, latency_ms, provider
                )
            else:
                captured_response_data = _extract_httpx_response(real_response)
                patcher._on_response(
                    request_data, captured_response_data, None, latency_ms, provider
                )

            return real_response

        _httpx.Client.send = _patched_httpx_send  # type: ignore[method-assign]

        # ---- async ----
        original_async_send = _httpx.AsyncClient.send
        self._frame["httpx.AsyncClient.send"] = original_async_send

        async def _patched_httpx_async_send(
            self_client: Any,
            request: Any,
            *,
            stream: bool = False,
            **kwargs: Any,
        ) -> Any:
            request_data = _extract_httpx_request(request)
            provider = _detect_provider(str(request.url)).name

            # Playback branch
            response_data = patcher._on_request(request_data, provider)
            if response_data is not None:
                return _build_httpx_response(
                    request,
                    response_data,
                    stream,
                    chunks=None,
                )

            # Record branch
            start = time.perf_counter()
            real_response: Any = await original_async_send(
                self_client, request, stream=stream, **kwargs
            )
            latency_ms = (time.perf_counter() - start) * 1000.0

            if stream:
                captured_chunks, captured_response_data = await _tee_httpx_stream_async(
                    real_response
                )
                patcher._on_response(
                    request_data, captured_response_data, captured_chunks, latency_ms, provider
                )
            else:
                captured_response_data = _extract_httpx_response(real_response)
                patcher._on_response(
                    request_data, captured_response_data, None, latency_ms, provider
                )

            return real_response

        _httpx.AsyncClient.send = _patched_httpx_async_send  # type: ignore[method-assign]

    def _uninstall_httpx(self) -> None:
        if "httpx.Client.send" in self._frame:
            _httpx.Client.send = self._frame["httpx.Client.send"]  # type: ignore[method-assign]
        if "httpx.AsyncClient.send" in self._frame:
            _httpx.AsyncClient.send = self._frame["httpx.AsyncClient.send"]  # type: ignore[method-assign]

    # ------------------------------------------------------------------
    # requests installation
    # ------------------------------------------------------------------

    def _install_requests(self) -> None:
        patcher = self

        original_requests_send = _requests.Session.send
        self._frame["requests.Session.send"] = original_requests_send

        def _patched_requests_send(
            self_session: Any,
            request: Any,
            **kwargs: Any,
        ) -> Any:
            request_data = _extract_requests_request(request)
            provider = _detect_provider(request.url or "").name

            # Playback branch
            response_data = patcher._on_request(request_data, provider)
            if response_data is not None:
                stream = kwargs.get("stream", False)
                return _build_requests_response(response_data, stream=stream)

            # Record branch
            start = time.perf_counter()
            real_response: Any = original_requests_send(self_session, request, **kwargs)
            latency_ms = (time.perf_counter() - start) * 1000.0

            stream = kwargs.get("stream", False)
            if stream:
                captured_chunks, captured_response_data = _tee_requests_stream(real_response)
                patcher._on_response(
                    request_data, captured_response_data, captured_chunks, latency_ms, provider
                )
            else:
                captured_response_data = _extract_requests_response(real_response)
                patcher._on_response(
                    request_data, captured_response_data, None, latency_ms, provider
                )

            return real_response

        _requests.Session.send = _patched_requests_send  # type: ignore[method-assign]

    def _uninstall_requests(self) -> None:
        if "requests.Session.send" in self._frame:
            _requests.Session.send = self._frame["requests.Session.send"]  # type: ignore[method-assign]
