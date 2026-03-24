from __future__ import annotations

import pytest

from vcr_llm.providers import (
    ProviderInfo,
    detect_provider,
    detect_provider_from_response,
    extract_streaming_usage,
    extract_usage,
)


# ---------------------------------------------------------------------------
# detect_provider — URL-based
# ---------------------------------------------------------------------------


def test_detect_openai():
    info = detect_provider("https://api.openai.com/v1/chat/completions")
    assert info.name == "openai"
    assert info.format == "openai"
    assert info.streaming_protocol == "sse_data_done"


def test_detect_anthropic():
    info = detect_provider("https://api.anthropic.com/v1/messages")
    assert info.name == "anthropic"
    assert info.format == "anthropic"
    assert info.streaming_protocol == "sse_anthropic"


def test_detect_mistral():
    info = detect_provider("https://api.mistral.ai/v1/chat/completions")
    assert info.name == "mistral"
    assert info.format == "openai"


def test_detect_cohere():
    info = detect_provider("https://api.cohere.com/v2/chat")
    assert info.name == "cohere"
    assert info.format == "cohere"
    assert info.streaming_protocol == "sse_cohere"


def test_detect_deepseek():
    info = detect_provider("https://api.deepseek.com/chat/completions")
    assert info.name == "deepseek"
    assert info.format == "openai"


def test_detect_together():
    info = detect_provider("https://api.together.xyz/v1/chat/completions")
    assert info.name == "together"
    assert info.format == "openai"


def test_detect_groq():
    info = detect_provider("https://api.groq.com/openai/v1/chat/completions")
    assert info.name == "groq"
    assert info.format == "openai"


def test_detect_fireworks():
    info = detect_provider("https://api.fireworks.ai/inference/v1/chat/completions")
    assert info.name == "fireworks"
    assert info.format == "openai"


def test_detect_openrouter():
    info = detect_provider("https://openrouter.ai/api/v1/chat/completions")
    assert info.name == "openrouter"
    assert info.format == "openai"


def test_detect_gemini():
    info = detect_provider(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"
    )
    assert info.name == "gemini"
    assert info.format == "gemini"
    assert info.streaming_protocol == "sse_gemini"


def test_detect_gemini_vertex():
    info = detect_provider("https://us-central1-aiplatform.googleapis.com/v1/projects/...")
    assert info.name == "gemini_vertex"
    assert info.format == "gemini"


def test_detect_azure_openai():
    info = detect_provider(
        "https://my-resource.openai.azure.com/openai/deployments/gpt-4/chat/completions"
    )
    assert info.name == "azure_openai"
    assert info.format == "openai"


def test_detect_bedrock():
    info = detect_provider(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-3/invoke"
    )
    assert info.name == "bedrock"
    assert info.format == "bedrock_converse"


def test_detect_ollama_native():
    info = detect_provider("http://localhost:11434/api/chat")
    assert info.name == "ollama"
    assert info.streaming_protocol == "ndjson"


def test_detect_ollama_openai_compat():
    info = detect_provider("http://localhost:11434/v1/chat/completions")
    assert info.name == "ollama"
    assert info.format == "openai"
    assert info.streaming_protocol == "sse_data_done"


def test_detect_localhost_litellm():
    info = detect_provider("http://localhost:8000/v1/chat/completions")
    assert info.name == "litellm_or_custom"


# ---------------------------------------------------------------------------
# detect_provider — header fallback
# ---------------------------------------------------------------------------


def test_detect_anthropic_via_header_fallback():
    info = detect_provider(
        "https://unknown-proxy.example.com/v1/messages",
        headers={"anthropic-version": "2023-06-01"},
    )
    assert info.name == "anthropic"
    assert info.format == "anthropic"


# ---------------------------------------------------------------------------
# detect_provider_from_response
# ---------------------------------------------------------------------------


def test_detect_from_response_anthropic():
    body = {"type": "message", "stop_reason": "end_turn", "content": []}
    info = detect_provider_from_response(body)
    assert info.name == "anthropic"


def test_detect_from_response_gemini():
    body = {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]}
    info = detect_provider_from_response(body)
    assert info.name == "gemini"


def test_detect_from_response_ollama():
    body = {"message": {"content": "Hi"}, "prompt_eval_count": 5, "eval_count": 3}
    info = detect_provider_from_response(body)
    assert info.name == "ollama"


# ---------------------------------------------------------------------------
# extract_usage — non-streaming
# ---------------------------------------------------------------------------


def test_extract_usage_openai_format():
    body = {
        "choices": [{"message": {"content": "Hi"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    result = extract_usage(body, provider="openai")
    assert result == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_extract_usage_anthropic_format():
    body = {
        "type": "message",
        "content": [{"type": "text", "text": "Hi"}],
        "usage": {"input_tokens": 20, "output_tokens": 4},
    }
    result = extract_usage(body, provider="anthropic")
    assert result == {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}


def test_extract_usage_gemini_format():
    body = {
        "candidates": [{"content": {"parts": [{"text": "Hi"}]}}],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 6,
            "totalTokenCount": 18,
        },
    }
    result = extract_usage(body, provider="gemini")
    assert result["prompt_tokens"] == 12
    assert result["completion_tokens"] == 6
    assert result["total_tokens"] == 18


def test_extract_usage_ollama_format():
    body = {
        "message": {"content": "Hi"},
        "prompt_eval_count": 8,
        "eval_count": 3,
    }
    result = extract_usage(body, provider="ollama")
    assert result == {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}


def test_extract_usage_cohere_format():
    body = {
        "text": "Hi",
        "usage": {
            "billed_units": {"input_tokens": 7, "output_tokens": 2},
            "tokens": {"input_tokens": 7, "output_tokens": 2},
        },
    }
    result = extract_usage(body, provider="cohere")
    assert result["prompt_tokens"] == 7
    assert result["completion_tokens"] == 2


def test_extract_usage_bedrock_format():
    body = {
        "output": {"message": {"content": [{"text": "Hi"}]}},
        "usage": {"inputTokens": 14, "outputTokens": 6, "totalTokens": 20},
    }
    result = extract_usage(body, provider="bedrock")
    assert result == {"prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20}


def test_extract_usage_none_body_returns_none():
    result = extract_usage({}, provider="openai")
    assert result is None


# ---------------------------------------------------------------------------
# extract_streaming_usage
# ---------------------------------------------------------------------------


def test_extract_streaming_usage_openai():
    chunks = [
        'data: {"choices":[{"delta":{"content":"Hi"},"index":0}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\n',
    ]
    result = extract_streaming_usage(chunks, provider="openai")
    assert result == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}


def test_extract_streaming_usage_anthropic():
    chunks = [
        '{"type":"message_start","message":{"usage":{"input_tokens":20,"output_tokens":0}}}',
        '{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}',
        '{"type":"message_delta","usage":{"output_tokens":3}}',
    ]
    result = extract_streaming_usage(chunks, provider="anthropic")
    assert result["prompt_tokens"] == 20
    assert result["completion_tokens"] == 3
    assert result["total_tokens"] == 23
