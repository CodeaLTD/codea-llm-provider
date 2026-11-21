"""``ResiliencePolicy.decide`` (Task 5b Step 1; AC-08.1, AC-08.2).

``decide`` is pure: the error, the candidate's send count, the time spent and a seeded ``rng`` in,
``retry``, ``failover`` or ``raise`` out.
"""

from __future__ import annotations

import random
from typing import ClassVar

import pytest
from conftest import BuildRig

from llm_provider import CallFailedOver, LLMSelection, ResolvedLLM
from llm_provider.resilience import (
    AttemptContext,
    Decision,
    ErrorInfo,
    ErrorKind,
    ResiliencePolicy,
    ResilientCaller,
)


def info(kind: ErrorKind, retry_after: float | None = None, status: int | None = None) -> ErrorInfo:
    return ErrorInfo(kind, status, None, retry_after, kind.value)


def decide(policy: ResiliencePolicy, error: ErrorInfo, *, attempt: int = 1, elapsed: float = 0.0) -> Decision:
    return policy.decide(error, attempt=attempt, elapsed=elapsed, rng=random.Random(7))


def test_policy_defaults() -> None:
    policy = ResiliencePolicy()

    assert (policy.enabled, policy.retry, policy.failover) == (True, True, True)
    assert policy.max_attempts_per_candidate == 3
    assert policy.max_retry_after_seconds == 60.0
    assert (policy.backoff_base_seconds, policy.backoff_max_seconds) == (1.0, 30.0)
    assert policy.deadline_seconds is None
    assert policy.retry_context_overflow_once is True
    assert policy.failover_on_context_overflow is True
    assert policy.failover_on_content_blocked is False


def test_retry_uses_retry_after_when_within_the_threshold() -> None:
    decision = decide(ResiliencePolicy(), info(ErrorKind.rate_limited, retry_after=2.0, status=429))

    assert decision == Decision("retry", 2.0)


class LongRateLimit(Exception):
    status_code = 429
    headers: ClassVar[dict[str, str]] = {"retry-after": "3600"}


def test_long_retry_after_fails_over_without_sleeping(build: BuildRig) -> None:
    decision = decide(ResiliencePolicy(), info(ErrorKind.rate_limited, retry_after=3600.0, status=429))
    assert decision == Decision("failover", 0.0)

    rig = build()
    waits: list[float] = []
    sends: list[str] = []

    def attempt(resolved: ResolvedLLM, ctx: AttemptContext) -> str:
        sends.append(resolved.provider)
        if resolved.provider == "openai":
            raise LongRateLimit("slow down")
        return "answer"

    candidates = rig.service.candidates(LLMSelection("openai", "gpt-4o"), fallbacks=[LLMSelection("anthropic", "c")])
    caller = ResilientCaller(rig.telemetry, sleep=waits.append, clock=lambda: 0.0, rng=random.Random(1))

    assert caller.call_sync(candidates, attempt) == "answer"
    assert waits == []
    assert sends == ["openai", "anthropic"]
    assert [e.error_kind for e in rig.sink.events if isinstance(e, CallFailedOver)] == ["rate_limited"]


def test_long_retry_after_raises_when_failover_is_off() -> None:
    decision = decide(ResiliencePolicy(failover=False), info(ErrorKind.rate_limited, retry_after=3600.0))

    assert decision.action == "raise"


def test_backoff_has_full_jitter_and_a_cap() -> None:
    policy = ResiliencePolicy(max_attempts_per_candidate=20, backoff_base_seconds=1.0, backoff_max_seconds=30.0)
    rng = random.Random(42)
    highest = []
    for attempt in range(1, 9):
        ceiling = min(30.0, 1.0 * 2 ** (attempt - 1))
        waits = []
        for _ in range(200):
            decision = policy.decide(info(ErrorKind.overloaded, status=503), attempt=attempt, elapsed=0.0, rng=rng)
            assert decision.action == "retry"
            waits.append(decision.wait_seconds)
        assert all(0.0 <= wait <= ceiling for wait in waits), attempt
        assert len(set(waits)) > 100  # jitter: the waits spread over the range
        highest.append(max(waits))

    assert highest[:5] == sorted(highest[:5])  # the range doubles until the cap
    assert highest[0] < 1.0 < highest[2]
    assert max(highest) <= 30.0 and highest[-1] > 20.0


def test_retries_stop_when_the_candidates_attempts_run_out() -> None:
    policy = ResiliencePolicy()  # 3 sends per candidate: retries after the first and the second

    assert decide(policy, info(ErrorKind.server_error, status=500), attempt=2).action == "retry"
    assert decide(policy, info(ErrorKind.server_error, status=500), attempt=3).action == "failover"


def test_quota_exhausted_fails_over_without_retrying() -> None:
    decision = decide(ResiliencePolicy(), info(ErrorKind.quota_exhausted, retry_after=1.0, status=429))

    assert decision.action == "failover"


def test_model_unavailable_fails_over() -> None:
    assert decide(ResiliencePolicy(), info(ErrorKind.model_unavailable, status=404)).action == "failover"


def test_context_overflow_retries_once_then_fails_over() -> None:
    policy = ResiliencePolicy()
    overflow = info(ErrorKind.context_overflow, status=400)

    assert decide(policy, overflow, attempt=1) == Decision("retry", 0.0)
    assert decide(policy, overflow, attempt=2).action == "failover"
    assert decide(ResiliencePolicy(retry_context_overflow_once=False), overflow).action == "failover"
    assert decide(ResiliencePolicy(failover_on_context_overflow=False), overflow, attempt=2).action == "raise"


def test_content_blocked_raises_unless_the_policy_allows_failover() -> None:
    blocked = info(ErrorKind.content_blocked, status=400)

    assert decide(ResiliencePolicy(), blocked).action == "raise"
    assert decide(ResiliencePolicy(failover_on_content_blocked=True), blocked).action == "failover"


@pytest.mark.parametrize("kind", [ErrorKind.auth, ErrorKind.bad_request, ErrorKind.unknown])
def test_auth_and_bad_request_raise_without_failover(kind: ErrorKind) -> None:
    assert decide(ResiliencePolicy(), info(kind, status=401)).action == "raise"


def test_deadline_turns_a_retry_into_a_failover() -> None:
    policy = ResiliencePolicy(deadline_seconds=10.0)
    limited = info(ErrorKind.rate_limited, retry_after=5.0, status=429)

    assert decide(policy, limited, elapsed=4.0) == Decision("retry", 5.0)
    assert decide(policy, limited, elapsed=6.0).action == "failover"


def test_retry_off_turns_every_retry_into_a_failover() -> None:
    policy = ResiliencePolicy(retry=False)

    assert decide(policy, info(ErrorKind.rate_limited, retry_after=1.0)).action == "failover"
    assert decide(policy, info(ErrorKind.context_overflow)).action == "failover"
