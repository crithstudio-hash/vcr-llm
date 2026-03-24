from __future__ import annotations

import pytest

from vcr_llm.stream import (
    capture_sse_chunks,
    detect_streaming_protocol,
    parse_sse_content,
    parse_sse_usage,
    replay_sse_chunks,
)


# ---------------------------------------------------------------------------
# detect_streaming_protocol
# ---------------------------------------------------------------------------


def test_detect_protocol_sse_data_done():
    chunks = [
        'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
        'data: [DONE]\n\n',
    ]
    assert detect_streaming_protocol(chunks) == "sse_data_done"


def test_detect_protocol_sse_anthropic():
    chunks = [
        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}\n\n',
    ]
    assert detect_streaming_protocol(chunks) == "sse_anthropic"


def test_detect_protocol_sse_gemini():
    chunks = [
        'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n',
    ]
    assert detect_streaming_protocol(chunks) == "sse_gemini"


def test_detect_protocol_sse_cohere():
    chunks = [
        'data: {"type":"content-delta","delta":{"message":{"content":{"text":"Hi"}}}}\n\n',
    ]
    assert detect_streaming_protocol(chunks) == "sse_cohere"


def test_detect_protocol_ndjson():
    chunks = [
        '{"model":"llama3","message":{"role":"assistant","content":"Hello"},"done":false}',
        '{"model":"llama3","message":{"role":"assistant","content":""},"done":true,"eval_count":5}',
    ]
    assert detect_streaming_protocol(chunks) == "ndjson"


def test_detect_protocol_empty_returns_unknown():
    assert detect_streaming_protocol([]) == "unknown"


# ---------------------------------------------------------------------------
# parse_sse_content
# ---------------------------------------------------------------------------


def test_parse_sse_content_openai_format():
    chunks = [
        'data: {"choices":[{"delta":{"role":"assistant"},"index":0}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Hello "},"index":0}]}\n\n',
        'data: {"choices":[{"delta":{"content":"world"},"index":0}]}\n\n',
        'data: [DONE]\n\n',
    ]
    result = parse_sse_content(chunks, protocol="sse_data_done")
    assert result == "Hello world"


def test_parse_sse_content_anthropic_format():
    chunks = [
        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":10}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":" world"}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]
    result = parse_sse_content(chunks, protocol="sse_anthropic")
    assert result == "Hello world"


def test_parse_sse_content_gemini_format():
    chunks = [
        'data: {"candidates":[{"content":{"parts":[{"text":"2+2="}],"role":"model"},"index":0}]}\n\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"4"}],"role":"model"},"index":0}]}\n\n',
    ]
    result = parse_sse_content(chunks, protocol="sse_gemini")
    assert result == "2+2=4"


def test_parse_sse_content_ndjson_ollama():
    chunks = [
        '{"message":{"role":"assistant","content":"Hello "},"done":false}',
        '{"message":{"role":"assistant","content":"there"},"done":false}',
        '{"message":{"role":"assistant","content":""},"done":true,"eval_count":3}',
    ]
    result = parse_sse_content(chunks, protocol="ndjson")
    assert result == "Hello there"


def test_parse_sse_content_empty_chunks():
    result = parse_sse_content([])
    assert result == ""


# ---------------------------------------------------------------------------
# parse_sse_usage
# ---------------------------------------------------------------------------


def test_parse_sse_usage_openai_format():
    chunks = [
        'data: {"choices":[{"delta":{"content":"Hi"},"index":0}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\n',
        'data: [DONE]\n\n',
    ]
    result = parse_sse_usage(chunks, protocol="sse_data_done")
    assert result == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}


def test_parse_sse_usage_anthropic_format():
    chunks = [
        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":15,"output_tokens":0}}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}\n\n',
        'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":5}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]
    result = parse_sse_usage(chunks, protocol="sse_anthropic")
    assert result["prompt_tokens"] == 15
    assert result["completion_tokens"] == 5
    assert result["total_tokens"] == 20


def test_parse_sse_usage_gemini_format():
    chunks = [
        'data: {"candidates":[{"content":{"parts":[{"text":"Hi"}]}}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":3}}\n\n',
    ]
    result = parse_sse_usage(chunks, protocol="sse_gemini")
    assert result["prompt_tokens"] == 5
    assert result["completion_tokens"] == 3
    assert result["total_tokens"] == 8


def test_parse_sse_usage_ollama_ndjson():
    chunks = [
        '{"message":{"role":"assistant","content":"Hi"},"done":false}',
        '{"done":true,"prompt_eval_count":8,"eval_count":4}',
    ]
    result = parse_sse_usage(chunks, protocol="ndjson")
    assert result["prompt_tokens"] == 8
    assert result["completion_tokens"] == 4
    assert result["total_tokens"] == 12


def test_parse_sse_usage_empty_chunks_returns_none():
    result = parse_sse_usage([])
    assert result is None


# ---------------------------------------------------------------------------
# replay_sse_chunks
# ---------------------------------------------------------------------------


def test_replay_sse_chunks_yields_bytes():
    chunks = ["data: hello\n\n", "data: world\n\n"]
    result = list(replay_sse_chunks(chunks))
    assert result == [b"data: hello\n\n", b"data: world\n\n"]


def test_replay_sse_chunks_empty_list():
    result = list(replay_sse_chunks([]))
    assert result == []


# ---------------------------------------------------------------------------
# capture_sse_chunks
# ---------------------------------------------------------------------------


def test_capture_sse_chunks_from_byte_iterator():
    raw = [
        b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        b"data: [DONE]\n\n",
    ]
    result = capture_sse_chunks(iter(raw))
    assert len(result) == 2
    assert "Hello" in result[0]
    assert "[DONE]" in result[1]
