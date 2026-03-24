"""Basic vcr-llm usage examples.

Run with: python examples/basic_usage.py
Note: Requires an OpenAI API key for the first run (recording).
Subsequent runs replay from the cassette with 0 API calls.
"""
from vcr_llm import Cassette, use_cassette

# Example 1: Context manager
def example_context_manager():
    with Cassette("examples/cassettes/hello.jsonl") as c:
        # Your LLM call here — first run records, subsequent runs replay
        print(f"Cassette mode: {c._resolved_mode}")
        print(f"Turns: {c.turns}")

# Example 2: Manual recording (no real API needed)
def example_manual_recording():
    with Cassette("examples/cassettes/manual.jsonl", mode="record") as c:
        c.record_turn(
            request={"messages": [{"role": "user", "content": "Hello"}]},
            response={"content": "Hi there!"},
            provider="custom",
            usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        )

    # Now replay
    with Cassette("examples/cassettes/manual.jsonl", mode="playback") as c:
        body = c.next_response()
        print(f"Replayed: {body}")
        print(f"Total tokens: {c.total_tokens}")

if __name__ == "__main__":
    example_manual_recording()
