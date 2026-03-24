"""CLI entry point for vcr-llm."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Windows UTF-8 workaround
# ---------------------------------------------------------------------------

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# ANSI color helpers
# ---------------------------------------------------------------------------

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_CYAN = "\033[36m"
_WHITE = "\033[37m"


def _c(text: str, *codes: str) -> str:
    """Wrap text in ANSI codes if stdout is a TTY."""
    if not sys.stdout.isatty():
        return text
    return "".join(codes) + text + _RESET


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Main CLI entry point for vcr-llm."""
    parser = argparse.ArgumentParser(
        prog="vcr-llm",
        description="Record and replay LLM API conversations for deterministic testing.",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("demo", help="Run zero-key multi-provider demo")

    play_parser = subparsers.add_parser("play", help="Verify a cassette file")
    play_parser.add_argument("cassette", help="Path to cassette JSONL file")

    args = parser.parse_args()

    if args.command == "play":
        _play(args.cassette)
    else:
        _demo()


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def _demo() -> None:
    """Run zero-key multi-provider demo."""
    from .models import (
        CassetteEntry,
        RequestData,
        ResponseData,
        UsageStats,
        entry_to_dict,
        entry_from_dict,
    )

    # Banner
    print()
    print(_c("  \u2550" * 49, _BOLD))
    print(_c("    vcr-llm \u2014 VCR.py for LLM agents", _BOLD))
    print("    Works with every major LLM provider. Zero deps.")
    print(_c("  \u2550" * 49, _BOLD))
    print()

    # ------------------------------------------------------------------
    # Gemini streaming chunks
    # ------------------------------------------------------------------
    gemini_chunks = [
        'data: {"candidates":[{"content":{"parts":[{"text":"First, "}],"role":"model"},"index":0}],"usageMetadata":{"promptTokenCount":25,"candidatesTokenCount":2}}\n\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"2+2=4. Then, "}],"role":"model"},"index":0}],"usageMetadata":{"promptTokenCount":25,"candidatesTokenCount":6}}\n\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"4\u00d73=12."}],"role":"model"},"index":0}],"usageMetadata":{"promptTokenCount":25,"candidatesTokenCount":9,"totalTokenCount":34}}\n\n',
    ]

    # ------------------------------------------------------------------
    # DeepSeek streaming chunks
    # ------------------------------------------------------------------
    deepseek_chunks = [
        'data: {"id":"chatcmpl-ds1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Let me ","reasoning_content":null},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-ds1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"verify: ","reasoning_content":null},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-ds1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"2+2=4, 4\u00d73=12. \u2713","reasoning_content":null},"finish_reason":"stop"}]}\n\n',
        'data: {"id":"chatcmpl-ds1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":12,"total_tokens":30}}\n\n',
    ]

    # ------------------------------------------------------------------
    # Build 5 hardcoded entries
    # ------------------------------------------------------------------
    entries: list[CassetteEntry] = [
        # Turn 0 — OpenAI (non-streaming)
        CassetteEntry(
            turn=0,
            provider="openai",
            request=RequestData(
                method="POST",
                url="https://api.openai.com/v1/chat/completions",
                body={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "What is 2+2?"}],
                },
            ),
            response=ResponseData(
                status=200,
                body={
                    "choices": [{"message": {"role": "assistant", "content": "4"}}],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 1,
                        "total_tokens": 13,
                    },
                },
            ),
            usage=UsageStats(prompt_tokens=12, completion_tokens=1, total_tokens=13),
        ),
        # Turn 1 — Anthropic (non-streaming)
        CassetteEntry(
            turn=1,
            provider="anthropic",
            request=RequestData(
                method="POST",
                url="https://api.anthropic.com/v1/messages",
                body={
                    "model": "claude-opus-4-5",
                    "messages": [{"role": "user", "content": "Now multiply by 3"}],
                },
            ),
            response=ResponseData(
                status=200,
                body={
                    "type": "message",
                    "content": [{"type": "text", "text": "12"}],
                    "usage": {"input_tokens": 15, "output_tokens": 1},
                },
            ),
            usage=UsageStats(prompt_tokens=15, completion_tokens=1, total_tokens=16),
        ),
        # Turn 2 — Gemini (streaming)
        CassetteEntry(
            turn=2,
            provider="gemini",
            request=RequestData(
                method="POST",
                url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent",
                body={
                    "contents": [{"role": "user", "parts": [{"text": "Explain step by step"}]}]
                },
            ),
            response=ResponseData(status=200, body=None),
            stream_chunks=gemini_chunks,
            usage=UsageStats(prompt_tokens=25, completion_tokens=9, total_tokens=34),
        ),
        # Turn 3 — Ollama (non-streaming)
        CassetteEntry(
            turn=3,
            provider="ollama",
            request=RequestData(
                method="POST",
                url="http://localhost:11434/api/chat",
                body={
                    "model": "llama3.2",
                    "messages": [{"role": "user", "content": "Summarize"}],
                },
            ),
            response=ResponseData(
                status=200,
                body={
                    "message": {"content": "2+2=4, 4x3=12"},
                    "prompt_eval_count": 20,
                    "eval_count": 8,
                },
            ),
            usage=UsageStats(prompt_tokens=20, completion_tokens=8, total_tokens=28),
        ),
        # Turn 4 — DeepSeek (streaming)
        CassetteEntry(
            turn=4,
            provider="deepseek",
            request=RequestData(
                method="POST",
                url="https://api.deepseek.com/chat/completions",
                body={
                    "messages": [{"role": "user", "content": "Verify reasoning"}]
                },
            ),
            response=ResponseData(status=200, body=None),
            stream_chunks=deepseek_chunks,
            usage=UsageStats(prompt_tokens=18, completion_tokens=12, total_tokens=30),
        ),
    ]

    # ------------------------------------------------------------------
    # Labels for display (question, answer, stream description)
    # ------------------------------------------------------------------
    _display: list[tuple[str, str]] = [
        ('"What is 2+2?"', '"4"'),
        ('"Now multiply by 3"', '"12"'),
        ('"Explain step by step"', "streamed (3 SSE)"),
        ('"Summarize"', '"2+2=4, 4x3=12"'),
        ('"Verify reasoning"', "streamed (4 SSE)"),
    ]

    tmpdir = tempfile.mkdtemp()
    cassette_path = Path(tmpdir) / "demo.jsonl"

    try:
        # ------------------------------------------------------------------
        # Phase 1: Recording
        # ------------------------------------------------------------------
        print(_c("  Phase 1: Recording 5 turns across 5 providers...", _BOLD))
        print()

        with open(cassette_path, "w", encoding="utf-8") as fh:
            for entry in entries:
                fh.write(json.dumps(entry_to_dict(entry)) + "\n")

        for entry in entries:
            question, answer = _display[entry.turn]
            _print_turn("recorded", entry, question, answer)

        print()

        # ------------------------------------------------------------------
        # Phase 2: Replaying
        # ------------------------------------------------------------------
        print(_c("  Phase 2: Replaying from cassette (0 API calls)...", _BOLD))
        print()

        replayed: list[CassetteEntry] = []
        with open(cassette_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    replayed.append(entry_from_dict(json.loads(line)))

        for entry in replayed:
            question, answer = _display[entry.turn]
            _print_turn("replayed", entry, question, answer)

        print()

        # ------------------------------------------------------------------
        # Results
        # ------------------------------------------------------------------
        providers_list = ["openai", "anthropic", "gemini", "ollama", "deepseek"]
        streaming_count = sum(1 for e in entries if e.stream_chunks)
        total_prompt = sum(e.usage.prompt_tokens for e in entries if e.usage)
        total_completion = sum(e.usage.completion_tokens for e in entries if e.usage)
        total_tokens = sum(e.usage.total_tokens for e in entries if e.usage)
        cassette_size_kb = cassette_path.stat().st_size / 1024

        print(_c("  Results:", _BOLD))
        print(
            f"    Providers: 5 ({_c(', '.join(providers_list), _CYAN)})"
        )
        print(
            f"    Turns: 5 | API calls: {_c('0', _GREEN)} | Streaming turns: {streaming_count}"
        )
        print(
            f"    Total tokens: {total_tokens} "
            f"(prompt: {total_prompt}, completion: {total_completion})"
        )
        print(f"    Cassette size: {cassette_size_kb:.1f} KB")
        print()

        # ------------------------------------------------------------------
        # Provider Detection
        # ------------------------------------------------------------------
        print(_c("  Provider Detection:", _BOLD))
        _detection = [
            ("openai",    "api.openai.com",                          "OpenAI format"),
            ("anthropic", "api.anthropic.com",                       "Messages API"),
            ("gemini",    "generativelanguage.googleapis.com",        "generateContent"),
            ("ollama",    "localhost:11434",                          "NDJSON native"),
            ("deepseek",  "api.deepseek.com",                        "OpenAI-compat + reasoning"),
        ]
        for provider, host, fmt in _detection:
            tick = _c("\u2713", _GREEN)
            name = _c(f"{provider:<12}", _CYAN)
            print(f"    {tick} {name} \u2014 {_c(host, _DIM)} \u2192 {fmt}")

        print()
        print(f"  {_c('14 providers supported. Zero configuration needed.', _DIM)}")
        print()

    finally:
        # Clean up temp file and directory
        try:
            cassette_path.unlink(missing_ok=True)
            Path(tmpdir).rmdir()
        except OSError:
            pass


def _print_turn(
    phase: str,
    entry: "CassetteEntry",
    question: str,
    answer: str,
) -> None:
    """Print a single recorded/replayed turn line."""
    arrow = _c("\u2192", _DIM)
    tick = _c(f"\u2713 {phase}", _GREEN)
    provider_label = _c(f"[{entry.provider}]", _CYAN)
    q = _c(question, _WHITE)
    print(f"    Turn {entry.turn}  {provider_label:<24}  {q} {arrow} {answer:<28} {tick}")


# ---------------------------------------------------------------------------
# Play
# ---------------------------------------------------------------------------


def _play(cassette_path: str) -> None:
    """Verify a cassette file can be loaded and display summary."""
    from .models import entry_from_dict

    path = Path(cassette_path)
    if not path.exists():
        print(_c(f"Error: {cassette_path} not found", _RED))
        sys.exit(1)

    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                try:
                    data = json.loads(line)
                    entries.append(entry_from_dict(data))
                except (json.JSONDecodeError, KeyError) as e:
                    print(_c(f"Error on line {i + 1}: {e}", _RED))
                    sys.exit(1)

    providers = set(e.provider for e in entries)
    streaming = sum(1 for e in entries if e.stream_chunks)
    total_tokens = sum(e.usage.total_tokens for e in entries if e.usage)

    print(f"\n  Cassette: {path.name}")
    print(f"  Turns: {len(entries)} | Streaming: {streaming}")
    print(f"  Providers: {', '.join(sorted(providers))}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  File size: {path.stat().st_size} bytes")
    print(_c("\n  \u2713 Cassette is valid\n", _GREEN))
