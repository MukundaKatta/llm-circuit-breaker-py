"""Tests for the @guard decorator."""

from __future__ import annotations

import asyncio

import pytest

from llm_circuit_breaker import (
    AsyncCircuitBreaker,
    BreakerConfig,
    CircuitBreaker,
    CircuitOpenError,
    guard,
    predicates,
)


def test_guard_decorator_routes_through_breaker():
    cb = CircuitBreaker(BreakerConfig(failure_threshold=2))

    calls = {"n": 0}

    @guard(cb)
    def chat(prompt: str) -> str:
        calls["n"] += 1
        raise RuntimeError("api_error")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            chat("hi")

    # Now the breaker is open — third call short-circuits.
    with pytest.raises(CircuitOpenError):
        chat("hi")

    assert calls["n"] == 2  # third call never ran


def test_guard_preserves_function_metadata():
    cb = CircuitBreaker()

    @guard(cb)
    def my_tool(prompt: str) -> str:
        """A nice docstring."""
        return f"got: {prompt}"

    assert my_tool.__name__ == "my_tool"
    assert my_tool.__doc__ == "A nice docstring."
    assert my_tool.__wrapped__.__name__ == "my_tool"  # type: ignore[attr-defined]


def test_guard_honors_should_count():
    """should_count=anthropic → only anthropic-shaped errors trip the breaker."""
    cb = CircuitBreaker(BreakerConfig(failure_threshold=2))

    class AuthError(Exception):
        pass

    @guard(cb, should_count=predicates.anthropic)
    def chat():
        raise AuthError("authentication_error")

    for _ in range(10):
        with pytest.raises(AuthError):
            chat()

    assert cb.stats().state.value == "closed"


def test_guard_async_breaker_returns_coroutine():
    cb = AsyncCircuitBreaker(BreakerConfig(failure_threshold=2))

    @guard(cb)
    async def chat(prompt: str) -> str:
        raise RuntimeError("overloaded_error")

    async def drive():
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await chat("hi")
        # Breaker is now open.
        with pytest.raises(CircuitOpenError):
            await chat("hi")
        return (await cb.stats()).state.value

    state = asyncio.run(drive())
    assert state == "open"


def test_guard_async_breaker_accepts_sync_fn():
    """Wrapping a sync fn with an AsyncCircuitBreaker still works (the
    underlying .call awaits the result regardless)."""
    cb = AsyncCircuitBreaker()

    @guard(cb)
    def add(a: int, b: int) -> int:
        return a + b

    async def drive():
        return await add(2, 3)

    assert asyncio.run(drive()) == 5
