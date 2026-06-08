"""Tests for the provider service-failure predicates."""

from __future__ import annotations

import pytest

from llm_circuit_breaker import CircuitBreaker, predicates


class FakeAnthropicError(Exception):
    pass


class FakeOpenAIError(Exception):
    pass


# ---------------------------------------------------------------------------
# per-provider matchers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_msg,should_match",
    [
        ("rate_limit_error: too many tokens", True),
        ("overloaded_error", True),
        ("api_error: 500", True),
        ("timeout while reading", True),
        ("authentication_error: bad key", False),
        ("permission_error", False),
    ],
)
def test_anthropic_predicate(exc_msg: str, should_match: bool):
    assert predicates.anthropic(FakeAnthropicError(exc_msg)) is should_match


@pytest.mark.parametrize(
    "exc_msg,should_match",
    [
        ("rate_limit_exceeded", True),
        ("server_error: 500", True),
        ("engine_overloaded", True),
        ("invalid_request_error", False),
        ("insufficient_quota", False),
    ],
)
def test_openai_predicate(exc_msg: str, should_match: bool):
    assert predicates.openai(FakeOpenAIError(exc_msg)) is should_match


@pytest.mark.parametrize(
    "exc_msg,should_match",
    [
        ("ThrottlingException", True),
        ("TooManyRequestsException", True),
        ("ServiceUnavailableException", True),
        ("AccessDeniedException", False),
        ("ValidationException", False),
    ],
)
def test_bedrock_predicate(exc_msg: str, should_match: bool):
    assert predicates.bedrock(Exception(exc_msg)) is should_match


@pytest.mark.parametrize(
    "exc_msg,should_match",
    [
        ("RESOURCE_EXHAUSTED", True),
        ("UNAVAILABLE", True),
        ("DEADLINE_EXCEEDED", True),
        ("INTERNAL", True),
        ("PERMISSION_DENIED", False),
        ("INVALID_ARGUMENT", False),
    ],
)
def test_gemini_predicate(exc_msg: str, should_match: bool):
    assert predicates.gemini(Exception(exc_msg)) is should_match


# ---------------------------------------------------------------------------
# http status helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,expected",
    [
        (200, False),
        (400, False),
        (401, False),
        (403, False),
        (408, True),
        (425, True),
        (429, True),
        (500, True),
        (502, True),
        (503, True),
        (504, True),
        (599, False),
    ],
)
def test_http_status_predicate(code: int, expected: bool):
    assert predicates.is_http_status_service_failure(code) is expected


# ---------------------------------------------------------------------------
# contains_any helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "s,patterns,expected",
    [
        ("rate_limit_error: oops", ("rate_limit_error", "timeout"), True),
        ("clean message", ("rate_limit_error", "timeout"), False),
        ("anything", (), False),
        ("Timeout", ("timeout",), False),  # case-sensitive
    ],
)
def test_contains_any(s: str, patterns: tuple[str, ...], expected: bool):
    assert predicates.contains_any(s, patterns) is expected


# ---------------------------------------------------------------------------
# any_of composer
# ---------------------------------------------------------------------------


def test_any_of_combines_detectors():
    detect = predicates.any_of(predicates.anthropic, predicates.openai)
    assert detect(Exception("rate_limit_error")) is True  # anthropic match
    assert detect(Exception("rate_limit_exceeded")) is True  # openai match
    assert detect(Exception("authentication_error")) is False  # neither


def test_any_of_empty_is_false():
    detect = predicates.any_of()
    assert detect(Exception("anything")) is False


# ---------------------------------------------------------------------------
# integration with the breaker
# ---------------------------------------------------------------------------


class _ProviderError(Exception):
    """Local exception class so test asserts target a specific type
    (ruff B017 forbids `pytest.raises(Exception)`)."""


def test_breaker_does_not_open_on_uncounted_errors():
    """Auth errors should not trip the breaker even after many in a row."""
    cb = CircuitBreaker()

    def boom():
        raise _ProviderError("authentication_error: bad key")

    for _ in range(20):
        with pytest.raises(_ProviderError):
            cb.call(boom, should_count=predicates.anthropic)

    stats = cb.stats()
    assert stats.state.value == "closed"
    assert stats.failure_count == 0
    # The total_failures counter still records them (for visibility) but
    # the breaker state stays Closed because they did not count.
    assert stats.total_failures == 20


def test_breaker_opens_on_counted_provider_errors():
    cb = CircuitBreaker()

    def boom():
        raise _ProviderError("overloaded_error")

    for _ in range(5):  # default failure_threshold is 5
        with pytest.raises(_ProviderError):
            cb.call(boom, should_count=predicates.anthropic)

    assert cb.stats().state.value == "open"
