from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vcr_llm.cassette import Cassette
from vcr_llm.models import (
    CassetteExhausted,
    CassetteMode,
    MatchError,
    RequestData,
    ResponseData,
    UsageStats,
    entry_to_dict,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_MISSING = object()


def _make_entry_dict(
    turn: int = 0,
    method: str = "POST",
    url: str = "https://api.openai.com/v1/chat/completions",
    body: dict | None = None,
    status: int = 200,
    resp_body: dict | None = None,
    provider: str = "openai",
    usage: dict | None | object = _MISSING,
) -> dict:
    if body is None:
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    if resp_body is None:
        resp_body = {
            "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
    if usage is _MISSING:
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    return {
        "turn": turn,
        "provider": provider,
        "request": {"method": method, "url": url, "body": body, "headers_subset": {}},
        "response": {"status": status, "body": resp_body, "headers_subset": {}},
        "stream_chunks": None,
        "latency_ms": 50.0,
        "usage": usage,
    }


def _write_cassette(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------


def test_cassette_context_manager_enters_and_exits_cleanly(tmp_path):
    cassette_path = tmp_path / "test.jsonl"
    # Write a dummy cassette so AUTO → PLAYBACK
    _write_cassette(cassette_path, [_make_entry_dict()])

    with Cassette(cassette_path) as c:
        assert c._active is True
    assert c._active is False


def test_cassette_context_manager_record_mode_creates_file(tmp_path):
    cassette_path = tmp_path / "new.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(
            request={"model": "gpt-4o", "messages": []},
            response={"choices": [{"message": {"content": "Hi"}}]},
            usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        )
    assert cassette_path.exists()


# ---------------------------------------------------------------------------
# record_turn / manual API
# ---------------------------------------------------------------------------


def test_record_turn_adds_entry(tmp_path):
    cassette_path = tmp_path / "manual.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(
            request={"model": "gpt-4o", "messages": []},
            response={"choices": []},
        )
        assert c.turns == 1


def test_record_turn_with_dict_wraps_request_and_response(tmp_path):
    cassette_path = tmp_path / "manual.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(
            request={"prompt": "hello"},
            response={"text": "world"},
            provider="custom",
        )
        entry = c.entries[0]
    assert entry.request.method == "POST"
    assert entry.request.url == "manual://custom"
    assert entry.response.status == 200


def test_record_turn_with_usage_dict(tmp_path):
    cassette_path = tmp_path / "manual.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(
            request={},
            response={},
            usage={"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        )
        assert c.entries[0].usage.total_tokens == 4


# ---------------------------------------------------------------------------
# next_response
# ---------------------------------------------------------------------------


def test_next_response_returns_body(tmp_path):
    cassette_path = tmp_path / "playback.jsonl"
    _write_cassette(cassette_path, [_make_entry_dict(resp_body={"answer": "42"})])

    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        body = c.next_response()
    assert body == {"answer": "42"}


def test_next_response_raises_cassette_exhausted(tmp_path):
    cassette_path = tmp_path / "playback.jsonl"
    _write_cassette(cassette_path, [_make_entry_dict()])

    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        c.next_response()
        with pytest.raises(CassetteExhausted):
            c.next_response()


# ---------------------------------------------------------------------------
# AUTO mode resolution
# ---------------------------------------------------------------------------


def test_auto_mode_record_when_file_missing(tmp_path):
    cassette_path = tmp_path / "nonexistent.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.AUTO) as c:
        assert c._resolved_mode is CassetteMode.RECORD


def test_auto_mode_playback_when_file_exists(tmp_path):
    cassette_path = tmp_path / "existing.jsonl"
    _write_cassette(cassette_path, [_make_entry_dict()])

    with Cassette(cassette_path, mode=CassetteMode.AUTO) as c:
        assert c._resolved_mode is CassetteMode.PLAYBACK


# ---------------------------------------------------------------------------
# Token aggregation
# ---------------------------------------------------------------------------


def test_total_tokens_aggregates_correctly(tmp_path):
    cassette_path = tmp_path / "multi.jsonl"
    entry1 = _make_entry_dict(turn=0, usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})
    entry2 = _make_entry_dict(turn=1, usage={"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11})
    _write_cassette(cassette_path, [entry1, entry2])

    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        pass
    assert c.total_tokens == 23


def test_total_tokens_zero_when_no_usage(tmp_path):
    cassette_path = tmp_path / "nousage.jsonl"
    entry = _make_entry_dict(usage=None)
    _write_cassette(cassette_path, [entry])

    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        pass
    assert c.total_tokens == 0


# ---------------------------------------------------------------------------
# stats property
# ---------------------------------------------------------------------------


def test_stats_property_returns_cassette_stats(tmp_path):
    cassette_path = tmp_path / "stats.jsonl"
    _write_cassette(cassette_path, [_make_entry_dict()])

    with Cassette(cassette_path, mode=CassetteMode.PLAYBACK) as c:
        stats = c.stats

    assert stats.total_turns == 1
    assert stats.total_tokens == 12
    assert "openai" in stats.providers


# ---------------------------------------------------------------------------
# JSONL file format
# ---------------------------------------------------------------------------


def test_jsonl_file_has_one_json_object_per_line(tmp_path):
    cassette_path = tmp_path / "output.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(request={}, response={"answer": "1"})
        c.record_turn(request={}, response={"answer": "2"})

    lines = cassette_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        parsed = json.loads(line)
        assert isinstance(parsed, dict)


def test_parent_directories_created_on_save(tmp_path):
    cassette_path = tmp_path / "nested" / "deep" / "cassette.jsonl"
    with Cassette(cassette_path, mode=CassetteMode.RECORD) as c:
        c.record_turn(request={}, response={})
    assert cassette_path.exists()


# ---------------------------------------------------------------------------
# strict_matching
# ---------------------------------------------------------------------------


def test_strict_matching_raises_match_error_on_body_mismatch(tmp_path):
    cassette_path = tmp_path / "strict.jsonl"
    recorded_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    incoming_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Bye"}]}

    entry = _make_entry_dict(body=recorded_body)
    _write_cassette(cassette_path, [entry])

    cassette = Cassette(cassette_path, mode=CassetteMode.PLAYBACK, strict_matching=True)
    cassette._start()
    try:
        req = RequestData(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            body=incoming_body,
        )
        with pytest.raises(MatchError):
            cassette._on_request(req, "openai")
    finally:
        cassette._stop()
