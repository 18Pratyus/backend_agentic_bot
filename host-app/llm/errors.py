class LlmProviderError(Exception):
    """The LLM provider itself failed (rate-limited, overloaded, network
    error) — not a bug in this app. Distinct from our own exceptions so it
    maps to 503, not 500."""
