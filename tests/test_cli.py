from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from vcr_llm.models import (
    CassetteEntry,
    RequestData,
    ResponseData,
    UsageStats,
    entry_to_dict,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_valid_cassette(path: Path) -> None:
    """Write a minimal valid single-entry JSONL cassette to *path*."""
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
            body={
                "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        ),
        usage=UsageStats(prompt_tokens=5, completion_tokens=1, total_tokens=6),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(entry_to_dict(entry)) + "\n")


def _run(*args: str, **kwargs) -> subprocess.CompletedProcess:
    """Run a vcr_llm subcommand and capture output as UTF-8."""
    return subprocess.run(
        [sys.executable, "-m", "vcr_llm", *args],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_demo_runs_without_error():
    result = _run("demo")
    assert result.returncode == 0


def test_play_with_valid_cassette_shows_summary(tmp_path):
    cassette_path = tmp_path / "valid.jsonl"
    _make_valid_cassette(cassette_path)

    result = _run("play", str(cassette_path))
    assert result.returncode == 0
    output = result.stdout + result.stderr
    assert "Turns" in output or "valid" in output.lower()


def test_play_with_missing_file_exits_with_error(tmp_path):
    missing = tmp_path / "does_not_exist.jsonl"
    result = _run("play", str(missing))
    assert result.returncode != 0


def test_main_with_no_args_runs_demo():
    result = _run()
    assert result.returncode == 0


def test_play_cassette_reports_turn_count(tmp_path):
    cassette_path = tmp_path / "turns.jsonl"
    _make_valid_cassette(cassette_path)

    result = _run("play", str(cassette_path))
    assert result.returncode == 0
    assert "1" in result.stdout  # one turn
