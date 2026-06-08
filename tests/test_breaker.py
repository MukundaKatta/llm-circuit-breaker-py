"""Tests for the sync `CircuitBreaker` and `AsyncCircuitBreaker`."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

from llm_circuit_breaker import (
    AsyncCircuitBreaker,
    BreakerConfig,
    BreakerState,
    CircuitBreaker,
    CircuitOpenError,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class _BoomError(Exception):
    """A counted server-side error."""


class _ClientError(Exception):
    """A non-counted caller-side error (e.g. 4xx)."""


def _is_server(exc: BaseException) -> bool:
    return isinstance(exc, _BoomError)


def _boom() -> int:
    raise _BoomError("server_error")


def _client_bug() -> int:
    raise _ClientError("bad_request")


def _ok() -> int:
    return 42


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------


def test_default_config_matches_rust_defaults() -> None:
    cfg = BreakerConfig()
    assert cfg.failure_threshold == 5
    assert cfg.recovery_timeout_s == 30.0
    assert cfg.half_open_max_calls == 1


def test_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="failure_threshold"):
        BreakerConfig(failure_threshold=0)
    with pytest.raises(ValueError, match="recovery_timeout_s"):
        BreakerConfig(recovery_timeout_s=-1.0)
    with pytest.raises(ValueError, match="half_open_max_calls"):
        BreakerConfig(half_open_max_calls=0)


# ---------------------------------------------------------------------------
# sync state transitions
# ---------------------------------------------------------------------------


def test_starts_closed() -> None:
    cb = CircuitBreaker()
    assert cb.state == BreakerState.CLOSED
    assert cb.failure_count == 0


def test_pass_through_when_closed_and_returns_value() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=3, recovery_timeout_s=1.0))
    assert cb.call(_ok) == 42
    assert cb.state == BreakerState.CLOSED


def test_opens_after_threshold_consecutive_failures() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=3, recovery_timeout_s=10.0))
    for _ in range(3):
        with pytest.raises(_BoomError):
            cb.call(_boom, should_count=_is_server)
    assert cb.state == BreakerState.OPEN
    # next call is short-circuited
    with pytest.raises(CircuitOpenError):
        cb.call(_ok, should_count=_is_server)


def test_uncounted_errors_do_not_open_the_breaker() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=2, recovery_timeout_s=1.0))
    for _ in range(10):
        with pytest.raises(_ClientError):
            cb.call(_client_bug, should_count=_is_server)
    assert cb.state == BreakerState.CLOSED
    assert cb.failure_count == 0


def test_success_resets_failure_count() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=3, recovery_timeout_s=1.0))
    for _ in range(2):
        with pytest.raises(_BoomError):
            cb.call(_boom, should_count=_is_server)
    assert cb.failure_count == 2
    assert cb.call(_ok, should_count=_is_server) == 42
    assert cb.failure_count == 0
    # one more failure should not flip
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    assert cb.state == BreakerState.CLOSED


def test_default_should_count_counts_every_exception() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=2, recovery_timeout_s=10.0))
    with pytest.raises(_ClientError):
        cb.call(_client_bug)
    with pytest.raises(_ClientError):
        cb.call(_client_bug)
    assert cb.state == BreakerState.OPEN


def test_stays_open_until_recovery_timeout() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.2))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    assert cb.state == BreakerState.OPEN
    # well within the window
    time.sleep(0.05)
    assert cb.state == BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        cb.call(_ok, should_count=_is_server)


def test_transitions_to_half_open_after_recovery_timeout() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.05))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    assert cb.state == BreakerState.OPEN
    time.sleep(0.1)
    # reading state triggers the Open -> HalfOpen check
    assert cb.state == BreakerState.HALF_OPEN


def test_half_open_success_closes_breaker() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.05))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    time.sleep(0.1)
    assert cb.call(_ok, should_count=_is_server) == 42
    assert cb.state == BreakerState.CLOSED
    assert cb.failure_count == 0


def test_half_open_failure_reopens_breaker() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.05))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    time.sleep(0.1)
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    assert cb.state == BreakerState.OPEN


def test_half_open_burst_budget_blocks_extra_probes() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.05))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    time.sleep(0.1)
    # First probe holds the slot; we simulate that by running a slow
    # function from one thread and racing a second from another.
    started = threading.Event()
    release = threading.Event()

    def slow_probe() -> int:
        started.set()
        release.wait(timeout=1.0)
        return 7

    out: list[int] = []

    def runner() -> None:
        out.append(cb.call(slow_probe, should_count=_is_server))

    t = threading.Thread(target=runner)
    t.start()
    assert started.wait(timeout=1.0)
    # second call now should hit the half-open burst cap
    with pytest.raises(CircuitOpenError):
        cb.call(_ok, should_count=_is_server)
    release.set()
    t.join(timeout=2.0)
    assert out == [7]
    # after the probe succeeds, the breaker is closed
    assert cb.state == BreakerState.CLOSED


def test_manual_reset_returns_to_closed() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=60.0))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    assert cb.state == BreakerState.OPEN
    cb.reset()
    assert cb.state == BreakerState.CLOSED
    assert cb.failure_count == 0
    # post-reset calls should pass through
    assert cb.call(_ok, should_count=_is_server) == 42


def test_stats_tracks_calls_successes_failures_short_circuits() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=2, recovery_timeout_s=60.0))
    assert cb.call(_ok, should_count=_is_server) == 42
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    with pytest.raises(CircuitOpenError):
        cb.call(_ok, should_count=_is_server)
    snap = cb.stats()
    assert snap.state == BreakerState.OPEN
    assert snap.total_calls == 4
    assert snap.total_successes == 1
    assert snap.total_failures == 2
    assert snap.total_short_circuits == 1
    assert snap.failure_count == 2
    assert snap.opened_at is not None


def test_call_supports_args_and_kwargs() -> None:
    cb = CircuitBreaker()

    def add(a: int, b: int, *, c: int = 0) -> int:
        return a + b + c

    assert cb.call(add, 1, 2, c=3) == 6


def test_thread_safety_concurrent_callers_open_breaker_cleanly() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=5, recovery_timeout_s=60.0))

    def hammer() -> None:
        for _ in range(50):
            with contextlib.suppress(_BoomError, CircuitOpenError):
                cb.call(_boom, should_count=_is_server)

    threads = [threading.Thread(target=hammer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    snap = cb.stats()
    assert snap.state == BreakerState.OPEN
    # 8 threads * 50 calls
    assert snap.total_calls == 400
    assert snap.total_successes == 0
    # at least failure_threshold actual failures should have run before
    # the breaker opened
    assert snap.total_failures >= 5
    # everything else short-circuited
    assert snap.total_failures + snap.total_short_circuits == 400


def test_circuit_open_error_message_includes_remaining_window() -> None:
    cb = CircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=1.0))
    with pytest.raises(_BoomError):
        cb.call(_boom, should_count=_is_server)
    with pytest.raises(CircuitOpenError) as exc_info:
        cb.call(_ok, should_count=_is_server)
    assert "circuit breaker is open" in str(exc_info.value)
    assert exc_info.value.recovery_timeout_s == 1.0
    assert exc_info.value.opened_at is not None


# ---------------------------------------------------------------------------
# async surface
# ---------------------------------------------------------------------------


async def test_async_starts_closed_and_pass_through() -> None:
    acb = AsyncCircuitBreaker()
    assert await acb.get_state() == BreakerState.CLOSED

    async def aok() -> int:
        return 99

    assert await acb.call(aok) == 99


async def test_async_opens_after_threshold() -> None:
    acb = AsyncCircuitBreaker(BreakerConfig(failure_threshold=2, recovery_timeout_s=0.05))

    async def aboom() -> int:
        raise _BoomError("oops")

    for _ in range(2):
        with pytest.raises(_BoomError):
            await acb.call(aboom, should_count=_is_server)
    assert await acb.get_state() == BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        await acb.call(aboom, should_count=_is_server)


async def test_async_half_open_success_closes() -> None:
    import asyncio

    acb = AsyncCircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.05))

    async def aboom() -> int:
        raise _BoomError("x")

    async def aok() -> int:
        return 7

    with pytest.raises(_BoomError):
        await acb.call(aboom, should_count=_is_server)
    assert await acb.get_state() == BreakerState.OPEN
    await asyncio.sleep(0.1)
    assert await acb.call(aok, should_count=_is_server) == 7
    assert await acb.get_state() == BreakerState.CLOSED


async def test_async_call_accepts_plain_sync_function() -> None:
    acb = AsyncCircuitBreaker()
    assert await acb.call(_ok) == 42


async def test_async_reset_clears_state_but_keeps_counters() -> None:
    acb = AsyncCircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=60.0))

    async def aboom() -> int:
        raise _BoomError("x")

    with pytest.raises(_BoomError):
        await acb.call(aboom, should_count=_is_server)
    assert await acb.get_state() == BreakerState.OPEN
    await acb.reset()
    assert await acb.get_state() == BreakerState.CLOSED
    snap = await acb.stats()
    # observability counters survive a manual reset
    assert snap.total_calls >= 1
    assert snap.total_failures >= 1


async def test_async_half_open_failure_reopens_breaker() -> None:
    import asyncio

    acb = AsyncCircuitBreaker(BreakerConfig(failure_threshold=1, recovery_timeout_s=0.05))

    async def aboom() -> int:
        raise _BoomError("x")

    with pytest.raises(_BoomError):
        await acb.call(aboom, should_count=_is_server)
    assert await acb.get_state() == BreakerState.OPEN
    await asyncio.sleep(0.1)
    # window elapsed -> HalfOpen; a counted failure on the probe re-opens
    with pytest.raises(_BoomError):
        await acb.call(aboom, should_count=_is_server)
    assert await acb.get_state() == BreakerState.OPEN


# ---------------------------------------------------------------------------
# config view
# ---------------------------------------------------------------------------


def test_config_property_exposes_supplied_config() -> None:
    cfg = BreakerConfig(failure_threshold=7, recovery_timeout_s=12.0, half_open_max_calls=2)
    assert CircuitBreaker(cfg).config is cfg


async def test_async_config_property_exposes_supplied_config() -> None:
    cfg = BreakerConfig(failure_threshold=4)
    assert AsyncCircuitBreaker(cfg).config is cfg
