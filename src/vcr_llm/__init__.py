"""vcr-llm -- Record and replay LLM API conversations for deterministic testing.

Works with 14 providers: OpenAI, Anthropic, Gemini, Mistral, Cohere, DeepSeek,
Ollama, Together, Groq, Fireworks, Azure OpenAI, Bedrock, OpenRouter, LiteLLM.

Quick start:
    from vcr_llm import use_cassette

    @use_cassette("tests/cassettes/my_flow.jsonl")
    def test_agent():
        result = my_agent("What is 2+2?")
        assert result == "4"  # 0 API calls. Deterministic. Free.
"""

from __future__ import annotations

__version__ = "0.1.0"

import functools
import inspect
from pathlib import Path
from typing import Any, Callable

from .cassette import Cassette
from .models import (
    CassetteEntry,
    CassetteExhausted,
    CassetteMode,
    CassetteStats,
    MatchError,
    RequestData,
    ResponseData,
    UsageStats,
)
from .providers import ProviderInfo, detect_provider


def use_cassette(
    path: str | Path,
    *,
    mode: str | CassetteMode = CassetteMode.AUTO,
    simulate_latency: bool = False,
    strict_matching: bool = False,
    **kwargs: Any,
) -> Callable:
    """Decorator that wraps a function with a Cassette context manager.

    Works on both sync and async functions. Can be used with or without parens:

        @use_cassette("flow.jsonl")
        def test_flow(): ...

        @use_cassette("flow.jsonl", mode="record")
        async def test_async_flow(): ...

    Args:
        path: Path to the cassette file (.jsonl).
        mode: Recording mode. One of ``CassetteMode.AUTO``, ``"record"``,
            ``"replay"``, or ``"none"``. Defaults to ``CassetteMode.AUTO``.
        simulate_latency: If ``True``, replay sleeps proportional to the
            recorded response time. Defaults to ``False``.
        strict_matching: If ``True``, raises ``MatchError`` on any request that
            does not exactly match a recorded entry. Defaults to ``False``.
        **kwargs: Additional keyword arguments forwarded to ``Cassette``.

    Returns:
        A decorator that installs the cassette around the wrapped function.
    """

    def decorator(fn: Callable) -> Callable:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kw: Any) -> Any:
                async with Cassette(
                    path,
                    mode=mode,
                    simulate_latency=simulate_latency,
                    strict_matching=strict_matching,
                    **kwargs,
                ) as c:  # noqa: F841
                    return await fn(*args, **kw)

            return async_wrapper
        else:

            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kw: Any) -> Any:
                with Cassette(
                    path,
                    mode=mode,
                    simulate_latency=simulate_latency,
                    strict_matching=strict_matching,
                    **kwargs,
                ) as c:  # noqa: F841
                    return fn(*args, **kw)

            return sync_wrapper

    return decorator


__all__ = [
    "__version__",
    "Cassette",
    "CassetteEntry",
    "CassetteExhausted",
    "CassetteMode",
    "CassetteStats",
    "MatchError",
    "RequestData",
    "ResponseData",
    "UsageStats",
    "ProviderInfo",
    "detect_provider",
    "use_cassette",
]
