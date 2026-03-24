from __future__ import annotations

from vcr_llm.normalizer import bodies_match, normalize_headers, normalize_request_body


# ---------------------------------------------------------------------------
# normalize_request_body — field stripping
# ---------------------------------------------------------------------------


def test_strips_timestamp():
    body = {"model": "gpt-4o", "messages": [], "timestamp": "2024-01-01"}
    result = normalize_request_body(body)
    assert "timestamp" not in result


def test_strips_seed():
    body = {"model": "gpt-4o", "messages": [], "seed": 42}
    result = normalize_request_body(body)
    assert "seed" not in result


def test_strips_stream_options():
    body = {"model": "gpt-4o", "messages": [], "stream_options": {"include_usage": True}}
    result = normalize_request_body(body)
    assert "stream_options" not in result


def test_strips_user_field():
    body = {"model": "gpt-4o", "messages": [], "user": "user-123"}
    result = normalize_request_body(body)
    assert "user" not in result


def test_strips_keep_alive():
    body = {"model": "llama3", "messages": [], "keep_alive": "5m"}
    result = normalize_request_body(body)
    assert "keep_alive" not in result


# ---------------------------------------------------------------------------
# normalize_request_body — float rounding
# ---------------------------------------------------------------------------


def test_rounds_temperature_to_two_decimal_places():
    body = {"model": "gpt-4o", "messages": [], "temperature": 0.6666666}
    result = normalize_request_body(body)
    assert result["temperature"] == 0.67


def test_rounds_top_p():
    body = {"model": "gpt-4o", "messages": [], "top_p": 0.9999}
    result = normalize_request_body(body)
    assert result["top_p"] == 1.0


# ---------------------------------------------------------------------------
# normalize_request_body — tools sorting
# ---------------------------------------------------------------------------


def test_sorts_tools_by_name():
    body = {
        "model": "gpt-4o",
        "messages": [],
        "tools": [
            {"name": "z_tool", "description": "last"},
            {"name": "a_tool", "description": "first"},
        ],
    }
    result = normalize_request_body(body)
    assert result["tools"][0]["name"] == "a_tool"
    assert result["tools"][1]["name"] == "z_tool"


# ---------------------------------------------------------------------------
# normalize_request_body — message order preservation
# ---------------------------------------------------------------------------


def test_preserves_message_array_order():
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ],
    }
    result = normalize_request_body(body)
    assert result["messages"][0]["content"] == "first"
    assert result["messages"][1]["content"] == "second"
    assert result["messages"][2]["content"] == "third"


# ---------------------------------------------------------------------------
# normalize_request_body — custom normalizers
# ---------------------------------------------------------------------------


def test_custom_normalizer_is_applied():
    def drop_model(b: dict) -> dict:
        b.pop("model", None)
        return b

    body = {"model": "gpt-4o", "messages": []}
    result = normalize_request_body(body, custom_normalizers=[drop_model])
    assert "model" not in result


# ---------------------------------------------------------------------------
# normalize_request_body — None / empty handling
# ---------------------------------------------------------------------------


def test_none_body_returns_empty_dict():
    result = normalize_request_body(None)
    assert result == {}


def test_empty_body_returns_empty_dict():
    result = normalize_request_body({})
    assert result == {}


# ---------------------------------------------------------------------------
# normalize_headers
# ---------------------------------------------------------------------------


def test_normalize_headers_strips_authorization():
    headers = {"Authorization": "Bearer sk-secret", "Content-Type": "application/json"}
    result = normalize_headers(headers)
    assert "authorization" not in result
    assert "content-type" in result


def test_normalize_headers_lowercases_keys():
    headers = {"Content-Type": "application/json", "X-Custom": "value"}
    result = normalize_headers(headers)
    assert "content-type" in result
    assert "x-custom" in result
    assert "Content-Type" not in result


def test_normalize_headers_strips_x_api_key():
    headers = {"x-api-key": "secret", "content-type": "application/json"}
    result = normalize_headers(headers)
    assert "x-api-key" not in result


def test_normalize_headers_none_returns_empty_dict():
    result = normalize_headers(None)
    assert result == {}


# ---------------------------------------------------------------------------
# bodies_match
# ---------------------------------------------------------------------------


def test_bodies_match_equivalent_bodies():
    body_a = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    body_b = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    assert bodies_match(body_a, body_b) is True


def test_bodies_match_different_messages():
    body_a = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
    body_b = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Bye"}]}
    assert bodies_match(body_a, body_b) is False


def test_bodies_match_strips_nondeterministic_fields_before_comparing():
    body_a = {"model": "gpt-4o", "messages": [], "seed": 1}
    body_b = {"model": "gpt-4o", "messages": [], "seed": 99}
    assert bodies_match(body_a, body_b) is True


def test_bodies_match_none_bodies():
    assert bodies_match(None, None) is True
