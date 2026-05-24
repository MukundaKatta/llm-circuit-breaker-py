"""llm-circuit-breaker - tiny circuit breaker for LLM API calls.

Retry libraries handle individual transient failures. This handles the
case where the provider is clearly down for everyone: stop calling for a
window, let one probe through, and re-close on success.

    from llm_circuit_breaker import CircuitBreaker, BreakerConfig, CircuitOpenError

    cb = CircuitBreaker(BreakerConfig(failure_threshold=5, recovery_timeout_s=30.0))

    try:
        resp = cb.call(client.chat_complete, request)
    except CircuitOpenError:
        # breaker short-circuited; do not retry
        ...

State machine:
    * Closed - calls pass through, failures are counted.
    * Open - after `failure_threshold` consecutive counted failures, all
      calls reject with `CircuitOpenError` until `recovery_timeout_s`
      elapses.
    * HalfOpen - one probe call is allowed through (configurable via
      `half_open_max_calls`). Success closes the breaker; failure
      re-opens it for another window.

`AsyncCircuitBreaker` mirrors the sync API for asyncio code paths.

Sibling to the Rust crate `llm-circuit-breaker`.
"""

from llm_circuit_breaker import predicates
from llm_circuit_breaker.breaker import (
    AsyncCircuitBreaker,
    BreakerConfig,
    BreakerState,
    BreakerStats,
    CircuitBreaker,
    CircuitOpenError,
    guard,
)

__version__ = "0.2.0"

__all__ = [
    "AsyncCircuitBreaker",
    "BreakerConfig",
    "BreakerState",
    "BreakerStats",
    "CircuitBreaker",
    "CircuitOpenError",
    "__version__",
    "guard",
    "predicates",
]
