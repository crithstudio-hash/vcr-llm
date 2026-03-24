from __future__ import annotations

import json
from pathlib import Path

import pytest

from vcr_llm import use_cassette
from vcr_llm.cassette import Cassette
from vcr_llm.models import (
    CassetteEntry,
    CassetteMode,
    RequestData,
    ResponseData,
    UsageStats,
    entry_from_dict,
    entry_to_dict,
)


# ---------------------------------------------------------------------------
# use_cassette decorator — sync
# ---------------------------------------------------------------------------


def test_use_cassette_decorator_sync_record_then_replay(tmp_path):
    """Record one turn manually, then read it back via the decorator."""
    cassette_path = tmp_path / "decorator.jsonl"

    # Pre-populate a cassette so the decorator enters PLAYBACK mode.
    entry = CassetteEntry(
        turn=0,
        provider="openai",
        request=RequestData(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
        ),
        response=ResponseData(
            status=200,
            body={"choices": [{"message": {"role": "assistant", "content": "Hello"}}]},
        ),
        usage=UsageStats(prompt_tokens=5, completion_tokens=1, total_tokens=6),
    )
    cassette_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cassette_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(entry_to_dict(entry)) + "\n")

    # The decorated function should execute inside a Cassette context.
    call_log: list[str] = []

    @use_cassette(str(cassette_path))
    def my_function() -> str:
        call_log.append("called")
        return "result"

    result = my_function()
    assert result == "result"
    assert call_log == ["called"]


def test_use_cassette_decorator_preserves_function_name(tmp_path):
    cassette_path = tmp_path / "meta.jsonl"

    @use_cassette(str(cassette_path))
    def my_named_function():
        pass

    assert my_named_function.__name__ == "my_named_function"


# ---------------------------------------------------------------------------
# Full round-trip via Cassette manually
# ---------------------------------------------------------------------------


def test_full_round_trip_record_and_read_back(tmp_path):
    cassette_path = tmp_path / "roundtrip.jsonl"

    # Record phase
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(
            request={"model": "gpt-4o", "messages": [{"role": "user", "content": "2+2?"}]},
            response={"choices": [{"message": {"role": "assistant", "content": "4"}}]},
            provider="openai",
            usage={"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
        )

    assert cassette_path.exists()

    # Read the raw file — each line must be a valid JSON object.
    lines = cassette_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    raw = json.loads(lines[0])
    assert raw["provider"] == "openai"
    assert raw["turn"] == 0

    # Playback phase — next_response should return the recorded body.
    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        body = c.next_response()

    assert body == {"choices": [{"message": {"role": "assistant", "content": "4"}}]}


def test_full_round_trip_multiple_turns(tmp_path):
    cassette_path = tmp_path / "multi.jsonl"

    responses = [
        {"answer": "first"},
        {"answer": "second"},
        {"answer": "third"},
    ]

    # Record
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        for i, resp in enumerate(responses):
            c.record_turn(request={"turn": i}, response=resp)

    # Playback — verify order preserved
    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        for expected in responses:
            body = c.next_response()
            assert body == expected


def test_cassette_entries_survive_jsonl_round_trip(tmp_path):
    cassette_path = tmp_path / "entries.jsonl"

    original = CassetteEntry(
        turn=0,
        provider="anthropic",
        request=RequestData(method="POST", url="https://api.anthropic.com/v1/messages"),
        response=ResponseData(
            status=200,
            body={"type": "message", "content": [{"type": "text", "text": "Hi"}]},
        ),
        usage=UsageStats(prompt_tokens=12, completion_tokens=3, total_tokens=15),
        latency_ms=200.0,
    )

    cassette_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cassette_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(entry_to_dict(original)) + "\n")

    with open(cassette_path, encoding="utf-8") as fh:
        loaded = entry_from_dict(json.loads(fh.readline()))

    assert loaded.turn == original.turn
    assert loaded.provider == original.provider
    assert loaded.request.url == original.request.url
    assert loaded.response.body == original.response.body
    assert loaded.usage.total_tokens == original.usage.total_tokens
    assert loaded.latency_ms == original.latency_ms
