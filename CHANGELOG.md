# Changelog

## 0.1.0 (2026-03-24)

Initial release.

- Record and replay LLM API conversations as JSONL cassette files
- Auto-detect 14 LLM providers from URL
- Provider-specific token usage normalization
- SSE streaming support with frame boundary preservation
- Pytest plugin with `@pytest.mark.vcr_llm` marker
- `use_cassette` decorator for both sync and async functions
- Manual `record_turn()` / `next_response()` API for custom providers
- Zero required dependencies
