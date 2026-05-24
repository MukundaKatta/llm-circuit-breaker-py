# llm-circuit-breaker-py

[![PyPI](https://img.shields.io/pypi/v/llm-circuit-breaker-py.svg)](https://pypi.org/project/llm-circuit-breaker-py/)
[![Python](https://img.shields.io/pypi/pyversions/llm-circuit-breaker-py.svg)](https://pypi.org/project/llm-circuit-breaker-py/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Tiny circuit breaker for LLM API calls.**

Retry libraries handle individual transient failures. This handles the
case where the provider is clearly down for everyone: stop calling for a
window, let one probe through, and re-close on success. Pairs with any
retry library.

Sibling to the Rust crate
[`llm-circuit-breaker`](https://crates.io/crates/llm-circuit-breaker).

## Install

```bash
pip install llm-circuit-breaker-py
```

## Use

```python
from llm_circuit_breaker import CircuitBreaker, BreakerConfig, CircuitOpenError

cb = CircuitBreaker(BreakerConfig(failure_threshold=5, recovery_timeout_s=30.0))

def is_server_or_throttle(err: Exception) -> bool:
    # only count errors that mean the provider itself is sick
    return isinstance(err, (TimeoutError, ConnectionError))

try:
    resp = cb.call(anthropic_client.messages_create, request, should_count=is_server_or_throttle)
except CircuitOpenError:
    # breaker short-circuited; do not retry
    ...
except Exception as e:
    # the call ran and raised; safe to retry via your retry library
    ...
```

## State machine

- **Closed**: calls pass through. Consecutive failures that pass
  `should_count` are counted. When the count hits `failure_threshold`,
  the breaker opens.
- **Open**: every `call` rejects immediately with `CircuitOpenError` and
  the wrapped function never runs. After `recovery_timeout_s` elapses,
  the breaker transitions to half-open on the next call.
- **HalfOpen**: a single probe call is allowed through. If it succeeds,
  the breaker closes and the failure count resets. If it fails (counted),
  the breaker re-opens for another window.

A success in any state closes the breaker and resets the failure count.

## Counting policy

The `should_count` callback decides whether a given exception counts as a
"service failure" for the breaker. Default policy counts every exception.
For real use, narrow it to provider-side failures (5xx, throttling,
timeouts) and skip caller bugs (4xx, validation, auth) so they don't
poison the breaker for everyone else.

### Built-in provider predicates

For the major LLM providers, you can drop in a ready-made detector:

```python
from llm_circuit_breaker import CircuitBreaker, predicates

cb = CircuitBreaker()
cb.call(call_anthropic, should_count=predicates.anthropic)
cb.call(call_openai,    should_count=predicates.openai)
cb.call(call_bedrock,   should_count=predicates.bedrock)
cb.call(call_gemini,    should_count=predicates.gemini)

# Or compose, for a router that talks to multiple providers:
detect = predicates.any_of(predicates.anthropic, predicates.openai)
cb.call(unified_router_call, should_count=detect)
```

Each detector matches `str(exc)` against the provider's documented
service-failure codes (`rate_limit_error`, `overloaded_error`, etc.) and
ignores caller-side failures (`authentication_error`, `invalid_request_error`).
The code lists track [llm-retry-py's `predicates`](https://pypi.org/project/llm-retry-py/)
so the two libs stay in sync.

There's also an HTTP-status helper when you've extracted the status off
your client's exception type:

```python
predicates.is_http_status_service_failure(429)   # True
predicates.is_http_status_service_failure(401)   # False
```

## `@guard` decorator

If you'd rather not sprinkle `cb.call(fn, ...)` at every call site:

```python
from llm_circuit_breaker import CircuitBreaker, guard, predicates

cb = CircuitBreaker()

@guard(cb, should_count=predicates.anthropic)
def chat(prompt):
    return client.messages.create(model="...", messages=[{"role": "user", "content": prompt}])

chat("hello")  # routed through the breaker; raises CircuitOpenError if open
```

Works with both `CircuitBreaker` and `AsyncCircuitBreaker`; the decorator
returns a coroutine wrapper when given an async breaker.

## Config

```python
from llm_circuit_breaker import BreakerConfig

BreakerConfig(
    failure_threshold=5,       # consecutive counted failures before Open
    recovery_timeout_s=30.0,   # seconds to stay Open before HalfOpen probe
    half_open_max_calls=1,     # max concurrent probes in HalfOpen
)
```

Defaults match the Rust crate: 5 failures, 30 second recovery, single
probe.

## Async

```python
from llm_circuit_breaker import AsyncCircuitBreaker, BreakerConfig

acb = AsyncCircuitBreaker(BreakerConfig(failure_threshold=3, recovery_timeout_s=10.0))

resp = await acb.call(client.chat_complete, request)
```

Same state machine, uses `asyncio.Lock` for the critical section. Pass
either a coroutine function or a plain function.

## Introspection

```python
cb.state              # BreakerState.CLOSED | OPEN | HALF_OPEN
cb.failure_count      # current consecutive counted failures
cb.stats()            # BreakerStats(state, failure_count, opened_at, total_calls, ...)
cb.reset()            # force back to Closed
```

## What it does NOT do

- No retry. Pair with your retry library of choice.
- No half-open burst probe by default (one probe at a time). Bump
  `half_open_max_calls` if you want more probes in flight.
- No HTTP. Doesn't talk to any LLM provider.
- No metrics emission. Read `cb.state` or `cb.stats()` from your own
  observability path.
- No persistence. State lives in process. For multi-process breakers,
  back it with Redis or similar.

## License

MIT
