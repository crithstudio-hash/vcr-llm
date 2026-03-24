from __future__ import annotations

import pytest

from vcr_llm.models import (
    CassetteEntry,
    CassetteExhausted,
    CassetteMode,
    CassetteStats,
    MatchError,
    RequestData,
    ResponseData,
    UsageStats,
    entry_from_dict,
    entry_to_dict,
)


# ---------------------------------------------------------------------------
# Dataclass construction
# ---------------------------------------------------------------------------


def test_request_data_fields():
    req = RequestData(method="POST", url="https://api.openai.com/v1/chat/completions")
    assert req.method == "POST"
    assert req.url == "https://api.openai.com/v1/chat/completions"
    assert req.body is None
    assert req.headers_subset == {}


def test_response_data_fields():
    resp = ResponseData(status=200, body={"choices": []})
    assert resp.status == 200
    assert resp.body == {"choices": []}
    assert resp.headers_subset == {}


def test_usage_stats_defaults():
    usage = UsageStats()
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0
    assert usage.total_tokens == 0


def test_usage_stats_with_values():
    usage = UsageStats(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5
    assert usage.total_tokens == 15


def test_cassette_entry_defaults():
    req = RequestData(method="GET", url="https://example.com")
    resp = ResponseData(status=200)
    entry = CassetteEntry(turn=0, request=req, response=resp)
    assert entry.provider == "unknown"
    assert entry.stream_chunks is None
    assert entry.latency_ms == 0.0
    assert entry.usage is None


def test_cassette_stats_defaults():
    stats = CassetteStats()
    assert stats.total_turns == 0
    assert stats.total_prompt_tokens == 0
    assert stats.total_completion_tokens == 0
    assert stats.total_tokens == 0
    assert stats.total_latency_ms == 0.0
    assert stats.providers == set()
    assert stats.streaming_turns == 0


# ---------------------------------------------------------------------------
# Round-trip serialization
# ---------------------------------------------------------------------------


def test_entry_to_dict_round_trip():
    req = RequestData(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        body={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
        headers_subset={"content-type": "application/json"},
    )
    resp = ResponseData(
        status=200,
        body={"choices": [{"message": {"role": "assistant", "content": "Hello"}}]},
        headers_subset={"content-type": "application/json"},
    )
    usage = UsageStats(prompt_tokens=10, completion_tokens=3, total_tokens=13)
    entry = CassetteEntry(
        turn=0,
        request=req,
        response=resp,
        provider="openai",
        latency_ms=123.4,
        usage=usage,
    )

    d = entry_to_dict(entry)
    reconstructed = entry_from_dict(d)

    assert reconstructed.turn == entry.turn
    assert reconstructed.provider == entry.provider
    assert reconstructed.request.method == entry.request.method
    assert reconstructed.request.url == entry.request.url
    assert reconstructed.request.body == entry.request.body
    assert reconstructed.response.status == entry.response.status
    assert reconstructed.response.body == entry.response.body
    assert reconstructed.latency_ms == entry.latency_ms
    assert reconstructed.usage.prompt_tokens == entry.usage.prompt_tokens
    assert reconstructed.usage.completion_tokens == entry.usage.completion_tokens
    assert reconstructed.usage.total_tokens == entry.usage.total_tokens


def test_entry_to_dict_none_usage():
    req = RequestData(method="POST", url="https://example.com")
    resp = ResponseData(status=200)
    entry = CassetteEntry(turn=0, request=req, response=resp)
    d = entry_to_dict(entry)
    assert d["usage"] is None


def test_entry_from_dict_partial_data():
    """entry_from_dict should handle missing optional fields gracefully."""
    data = {
        "turn": 0,
        "request": {"method": "POST", "url": "https://example.com"},
        "response": {"status": 200},
    }
    entry = entry_from_dict(data)
    assert entry.turn == 0
    assert entry.provider == "unknown"
    assert entry.request.body is None
    assert entry.request.headers_subset == {}
    assert entry.response.body is None
    assert entry.response.headers_subset == {}
    assert entry.stream_chunks is None
    assert entry.latency_ms == 0.0
    assert entry.usage is None


# ---------------------------------------------------------------------------
# MatchError
# ---------------------------------------------------------------------------


def test_match_error_no_entries_message():
    req = RequestData(method="POST", url="https://example.com")
    err = MatchError(turn=3, actual=req, expected=None)
    assert "no more entries in cassette" in str(err)
    assert "turn 3" in str(err)


def test_match_error_mismatch_message():
    req_a = RequestData(method="POST", url="https://example.com")
    req_b = RequestData(method="POST", url="https://other.com")
    err = MatchError(turn=1, actual=req_a, expected=req_b)
    assert "request mismatch at turn 1" in str(err)


def test_match_error_stores_turn_and_actual():
    req = RequestData(method="POST", url="https://example.com")
    err = MatchError(turn=5, actual=req)
    assert err.turn == 5
    assert err.actual is req
    assert err.expected is None


# ---------------------------------------------------------------------------
# CassetteExhausted
# ---------------------------------------------------------------------------


def test_cassette_exhausted_is_exception():
    assert issubclass(CassetteExhausted, Exception)


def test_cassette_exhausted_can_be_raised():
    with pytest.raises(CassetteExhausted):
        raise CassetteExhausted("out of entries")


# ---------------------------------------------------------------------------
# CassetteMode
# ---------------------------------------------------------------------------


def test_cassette_mode_values():
    assert CassetteMode.RECORD.value == "record"
    assert CassetteMode.PLAYBACK.value == "playback"
    assert CassetteMode.AUTO.value == "auto"


def test_cassette_mode_from_string():
    assert CassetteMode("record") is CassetteMode.RECORD
    assert CassetteMode("playback") is CassetteMode.PLAYBACK
    assert CassetteMode("auto") is CassetteMode.AUTO
