"""Pytest plugin for vcr-llm.

Registered via ``[project.entry-points."pytest11"]`` in pyproject.toml.
Provides the ``@pytest.mark.vcr_llm`` marker and the ``vcr_cassette`` fixture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Generator

# Pytest is an optional dependency — guard the import so the module is
# importable even when pytest is not installed (e.g. during packaging).
try:
    import pytest

    _HAS_PYTEST = True
except ImportError:
    _HAS_PYTEST = False

if _HAS_PYTEST:
    from .cassette import Cassette
    from .models import CassetteMode

    def pytest_configure(config: pytest.Config) -> None:
        """Register the vcr_llm marker.

        Args:
            config: The active pytest configuration object.
        """
        config.addinivalue_line(
            "markers",
            "vcr_llm(cassette_path, *, mode='auto', **kwargs): "
            "Record or replay LLM API calls from a cassette file.",
        )

    @pytest.fixture
    def vcr_cassette(request: pytest.FixtureRequest) -> Generator[Cassette, None, None]:
        """Fixture that provides a :class:`~vcr_llm.cassette.Cassette` instance.

        Reads config from the ``@pytest.mark.vcr_llm`` marker if present,
        otherwise auto-generates a cassette path based on the test node ID.

        The cassette file is placed under ``<rootdir>/tests/cassettes/`` when
        no explicit path is supplied.  The node ID is sanitised by replacing
        ``::`` and path separators with ``__`` so the filename is valid on all
        platforms.

        The fixture yields the live :class:`~vcr_llm.cassette.Cassette` so
        tests can assert on aggregated stats after the call under test returns.

        Usage with explicit path::

            @pytest.mark.vcr_llm("cassettes/my_flow.jsonl")
            def test_agent(vcr_cassette):
                result = my_agent("Hello")
                assert vcr_cassette.total_tokens > 0

        Usage with explicit path and mode override::

            @pytest.mark.vcr_llm("cassettes/my_flow.jsonl", mode="record")
            def test_agent(vcr_cassette):
                result = my_agent("Hello")
                assert vcr_cassette.turns == 1

        Usage without marker (auto-named cassette)::

            def test_agent(vcr_cassette):
                result = my_agent("Hello")
                assert vcr_cassette.turns == 1

        Args:
            request: The pytest ``FixtureRequest`` for the current test item.

        Yields:
            An active :class:`~vcr_llm.cassette.Cassette` context.
        """
        marker = request.node.get_closest_marker("vcr_llm")

        if marker:
            path: str | None = marker.args[0] if marker.args else None
            kwargs: dict[str, Any] = dict(marker.kwargs)
        else:
            path = None
            kwargs = {}

        if path is None:
            # Auto-generate path: <rootdir>/tests/cassettes/<sanitised_node_id>.jsonl
            # Sanitise "::", "/" and "\" so the result is a valid filename on
            # Windows and POSIX alike.
            cassettes_dir = Path(request.config.rootdir) / "tests" / "cassettes"
            safe_name = (
                request.node.nodeid
                .replace("::", "__")
                .replace("/", "__")
                .replace("\\", "__")
            )
            path = str(cassettes_dir / f"{safe_name}.jsonl")
            resolved = Path(path).resolve()
            cassettes_resolved = cassettes_dir.resolve()
            if not str(resolved).startswith(str(cassettes_resolved)):
                raise ValueError(f"Cassette path escapes cassettes directory: {path}")

        mode: CassetteMode | str = kwargs.pop("mode", CassetteMode.AUTO)
        if isinstance(mode, str):
            mode = CassetteMode(mode)

        cassette = Cassette(path, mode=mode, **kwargs)
        with cassette:
            yield cassette
