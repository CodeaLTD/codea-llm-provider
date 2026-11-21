"""``ResilientCaller.call`` and ``call_sync`` (Task 5b Step 1; AC-08.2 to AC-08.5).

``sleep`` records each wait and moves a fake clock, ``rng`` is seeded, and the host's ``attempt``
plays a script: an exception to raise, or a value to return, per send.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from typing import Any

import pytest
from conftest import BuildRig, Rig

from llm_provider import (
    CallCompleted,
    CallFailed,
    CallFailedOver,
    CallRetried,
    CallStarted,
    CandidateSkipped,
    ContentBlockedError,
    ContextOverflowError,
    LLMSelection,
    ModelProfile,
    ModelUnavailableError,
    ProviderRequestError,
    ProviderSpec,
    QuotaExhaustedError,
    RateLimitedError,
    ResolvedLLM,
    RoleSettings,
    Secret,
    StoredCredential,
)
from llm_provider.resilience import (
    AttemptContext,
    ErrorKind,
    ResiliencePolicy,
    ResilientCaller,
)

OPENAI = LLMSelection("openai", "gpt-4o")
ANTHROPIC = LLMSelection("anthropic", "claude-sonnet-4-5")
KEY = "live-key-for-the-test-0042"  # none of scrub's own patterns match it
PROMPT = "ZEBRA-prompt-fragment-9f3a"


class ProviderError(Exception):
    """What an SDK's status error looks like from outside: a status, a code and the response headers."""

    def __init__(
        self,
        status_code: int,
        message: str = "provider said no",
        *,
        code: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.headers = {"retry-after": str(retry_after)} if retry_after is not None else {}


def rate_limited(retry_after: float = 2.0) -> ProviderError:
    return ProviderError(429, "Rate limit reached", retry_after=retry_after)


def not_found() -> ProviderError:
    return ProviderError(404, "The model does not exist", code="model_not_found")


def overflow() -> ProviderError:
    return ProviderError(400, f"This model's maximum context length is 8192 tokens. {PROMPT}")


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Sleeps:
    """A recording ``sleep`` that moves the fake clock on."""

    def __init__(self, clock: FakeClock) -> None:
        self.waits: list[float] = []
        self._clock = clock

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
        self._clock.now += seconds


class Script:
    """The host's ``attempt``: one outcome per send, recording where each send went and its context."""

    def __init__(self, *outcomes: Any) -> None:
        self._outcomes = list(outcomes)
        self.sends: list[tuple[str, AttemptContext]] = []

    def run(self, resolved: ResolvedLLM, ctx: AttemptContext) -> Any:
        self.sends.append((resolved.provider, ctx))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def __call__(self, resolved: ResolvedLLM, ctx: AttemptContext) -> Any:
        return self.run(resolved, ctx)

    @property
    def providers(self) -> list[str]:
        return [provider for provider, _ in self.sends]


class Harness:
    def __init__(self, rig: Rig, policy: ResiliencePolicy | None = None) -> None:
        self.rig = rig
        self.clock = FakeClock()
        self.sleeps = Sleeps(self.clock)
        self.caller = ResilientCaller(
            rig.telemetry, policy=policy, sleep=self.sleeps, clock=self.clock, rng=random.Random(3)
        )

    def events(self, cls: type) -> list[Any]:
        return [e for e in self.rig.sink.events if isinstance(e, cls)]


def two_candidates(rig: Rig, **kwargs: Any) -> list[ResolvedLLM]:
    return rig.service.candidates(OPENAI, fallbacks=[ANTHROPIC], **kwargs)


def windowed_specs(windows: Sequence[tuple[str, int | None]]) -> list[ProviderSpec]:
    """Keyless providers, one per ``(id, context_window)``."""
    return [
        ProviderSpec(
            id=provider_id,
            display_name=provider_id,
            default_model="m",
            api="openai_compatible",
            credential_key=None,
            default_base_url="http://localhost:9/v1",
            model_profiles={"*": ModelProfile(context_window=window)},
        )
        for provider_id, window in windows
    ]


# -- the call ---------------------------------------------------------------------------------


async def test_first_attempt_success_emits_one_completed_call(build: BuildRig) -> None:
    harness = Harness(build())
    script = Script("answer")

    result = await harness.caller.call(two_candidates(harness.rig), script)

    assert result == "answer"
    assert script.providers == ["openai"]
    assert [type(e) for e in harness.rig.sink.events] == [CallStarted, CallCompleted]
    completed = harness.events(CallCompleted)[0]
    assert completed.attrs["attempt"] == 1 and len(completed.attrs["request_id"]) == 32
    assert harness.sleeps.waits == []


async def test_429_with_retry_after_waits_then_succeeds(build: BuildRig) -> None:
    harness = Harness(build())
    script = Script(rate_limited(2.0), "answer")

    result = await harness.caller.call(two_candidates(harness.rig), script)

    assert result == "answer"
    assert harness.sleeps.waits == [2.0]
    assert script.providers == ["openai", "openai"]
    [retried] = harness.events(CallRetried)
    assert (retried.provider, retried.attempt, retried.error_kind, retried.wait_seconds) == (
        "openai",
        1,
        "rate_limited",
        2.0,
    )
    failed, completed = harness.events(CallFailed)[0], harness.events(CallCompleted)[0]
    assert failed.error_kind == "rate_limited"
    assert (failed.attrs["attempt"], completed.attrs["attempt"]) == (1, 2)
    assert failed.attrs["request_id"] == completed.attrs["request_id"] == retried.request_id


async def test_failover_to_the_next_candidate_emits_call_failed_over(build: BuildRig) -> None:
    harness = Harness(build())
    script = Script(not_found(), "answer")

    result = await harness.caller.call(two_candidates(harness.rig), script)

    assert result == "answer"
    assert script.providers == ["openai", "anthropic"]
    assert harness.sleeps.waits == []
    [failed_over] = harness.events(CallFailedOver)
    assert (failed_over.provider, failed_over.error_kind, failed_over.to_provider, failed_over.to_model) == (
        "openai",
        "model_unavailable",
        "anthropic",
        "claude-sonnet-4-5",
    )
    assert script.sends[1][1] == AttemptContext(1, 1, script.sends[1][1].previous_error)
    completed = harness.events(CallCompleted)[0]
    assert completed.attrs["request_id"] == failed_over.request_id and completed.attrs["attempt"] == 1


async def test_failover_that_ends_in_failure_raises_the_last_kind_with_every_attempt(build: BuildRig) -> None:
    harness = Harness(build())
    last = rate_limited(1.0)
    script = Script(not_found(), rate_limited(1.0), rate_limited(1.0), last)

    with pytest.raises(RateLimitedError) as caught:
        await harness.caller.call(two_candidates(harness.rig), script)

    error = caught.value
    assert script.providers == ["openai", "anthropic", "anthropic", "anthropic"]
    assert error.__cause__ is last
    assert (error.kind, error.provider, error.model, error.status_code) == (
        "rate_limited",
        "anthropic",
        "claude-sonnet-4-5",
        429,
    )
    assert [(a.provider, a.kind, a.status_code, a.wait_seconds) for a in error.attempts] == [
        ("openai", "model_unavailable", 404, None),
        ("anthropic", "rate_limited", 429, 1.0),
        ("anthropic", "rate_limited", 429, 1.0),
        ("anthropic", "rate_limited", 429, None),
    ]
    assert harness.sleeps.waits == [1.0, 1.0]


async def test_single_candidate_raises_the_typed_error(build: BuildRig) -> None:
    harness = Harness(build())
    original = ProviderError(429, "You exceeded your current quota", code="insufficient_quota")
    script = Script(original)

    with pytest.raises(QuotaExhaustedError) as caught:
        await harness.caller.call(harness.rig.service.candidates(OPENAI), script)

    assert caught.value.__cause__ is original
    assert caught.value.kind == ErrorKind.quota_exhausted
    assert script.providers == ["openai"]
    assert str(caught.value) == "You exceeded your current quota"


async def test_content_filter_finish_reason_is_content_blocked(build: BuildRig) -> None:
    harness = Harness(build())
    script = Script({"finish_reason": "content_filter"}, "never sent")

    with pytest.raises(ContentBlockedError) as caught:
        await harness.caller.call(
            two_candidates(harness.rig), script, finish_reason_of=lambda reply: reply["finish_reason"]
        )

    assert caught.value.kind == "content_blocked"
    assert script.providers == ["openai"]  # content_blocked does not fail over by default
    [failed] = harness.events(CallFailed)
    assert failed.error_kind == "content_blocked"
    assert harness.events(CallCompleted) == []


async def test_finish_reason_is_recorded_on_the_completed_call(build: BuildRig) -> None:
    harness = Harness(build())

    await harness.caller.call(
        two_candidates(harness.rig), Script({"finish_reason": "stop"}), finish_reason_of=lambda r: r["finish_reason"]
    )

    assert harness.events(CallCompleted)[0].finish_reason == "stop"


async def test_attempt_context_carries_the_previous_error_after_context_overflow(build: BuildRig) -> None:
    harness = Harness(build())
    script = Script(overflow(), "answer")

    await harness.caller.call(two_candidates(harness.rig), script)

    first, second = (ctx for _, ctx in script.sends)
    assert first == AttemptContext(attempt=1, candidate_index=0, previous_error=None)
    assert (second.attempt, second.candidate_index) == (2, 0)
    assert second.previous_error is not None
    assert second.previous_error.kind == ErrorKind.context_overflow
    assert PROMPT not in second.previous_error.message
    assert harness.sleeps.waits == []  # the host shrinks its prompt at once: no wait


async def test_cancellation_is_never_retried(build: BuildRig) -> None:
    harness = Harness(build())
    script = Script(asyncio.CancelledError(), "never sent")

    with pytest.raises(asyncio.CancelledError):
        await harness.caller.call(two_candidates(harness.rig), script)

    sync_script = Script(KeyboardInterrupt(), "never sent")
    sync_caller = Harness(harness.rig).caller
    with pytest.raises(KeyboardInterrupt):
        sync_caller.call_sync(two_candidates(harness.rig), sync_script.run)

    assert script.providers == ["openai"] and sync_script.providers == ["openai"]
    assert harness.events(CallRetried) == [] and harness.events(CallFailedOver) == []
    assert len(harness.events(CallFailed)) == 2


def test_call_sync_follows_the_same_rules(build: BuildRig) -> None:
    harness = Harness(build())
    retried = Script(rate_limited(2.0), "first")
    failed_over = Script(not_found(), "second")

    assert harness.caller.call_sync(two_candidates(harness.rig), retried.run) == "first"
    assert harness.caller.call_sync(two_candidates(harness.rig), failed_over.run) == "second"

    assert retried.providers == ["openai", "openai"]
    assert failed_over.providers == ["openai", "anthropic"]
    assert harness.sleeps.waits == [2.0]
    assert len(harness.events(CallRetried)) == 1 and len(harness.events(CallFailedOver)) == 1

    with pytest.raises(QuotaExhaustedError):
        harness.caller.call_sync(
            harness.rig.service.candidates(OPENAI), Script(ProviderError(429, code="insufficient_quota")).run
        )


async def test_messages_in_raised_errors_are_scrubbed(build: BuildRig) -> None:
    harness = Harness(build())
    users = {"openai": StoredCredential(Secret(KEY))}
    candidates = harness.rig.service.candidates(OPENAI, user_credentials=users)

    with pytest.raises(QuotaExhaustedError) as quota:
        await harness.caller.call(
            candidates, Script(ProviderError(429, f"quota gone for key {KEY}", code="insufficient_quota"))
        )
    with pytest.raises(ProviderRequestError) as bad:
        await harness.caller.call(candidates, Script(ProviderError(400, f"bad field near {PROMPT}")))

    assert KEY not in str(quota.value) and "quota gone" in str(quota.value)
    assert PROMPT not in str(bad.value) and "withheld" in str(bad.value)


# -- context overflow -------------------------------------------------------------------------


async def test_context_overflow_retries_once_on_call_only_then_fails_over_to_a_larger_window(
    build: BuildRig,
) -> None:
    rig = build(specs=windowed_specs([("small", 8192), ("large", 32768)]), default_provider="small")
    harness = Harness(rig)
    script = Script(overflow(), overflow(), "answer")

    result = await harness.caller.call(
        rig.service.candidates(LLMSelection("small", "m"), fallbacks=[LLMSelection("large", "m")]), script
    )

    assert result == "answer"
    assert script.providers == ["small", "small", "large"]
    assert [e.error_kind for e in harness.events(CallRetried)] == ["context_overflow"]
    assert [e.to_provider for e in harness.events(CallFailedOver)] == ["large"]


async def test_overflow_skips_a_known_smaller_window_and_tries_an_unknown_one(build: BuildRig) -> None:
    specs = windowed_specs([("eight", 8192), ("four", 4096), ("unknown", None)])
    rig = build(specs=specs, default_provider="eight")
    harness = Harness(rig)
    script = Script(overflow(), overflow(), "answer")
    candidates = rig.service.candidates(
        LLMSelection("eight", "m"), fallbacks=[LLMSelection("four", "m"), LLMSelection("unknown", "m")]
    )

    await harness.caller.call(candidates, script)

    assert script.providers == ["eight", "eight", "unknown"]
    [skipped] = harness.events(CandidateSkipped)
    assert (skipped.provider, skipped.reason) == ("four", "context_too_small")
    [failed_over] = harness.events(CallFailedOver)
    assert failed_over.to_provider == "unknown"
    assert skipped.request_id == failed_over.request_id


async def test_overflow_on_the_last_candidate_raises_context_overflow(build: BuildRig) -> None:
    harness = Harness(build())

    with pytest.raises(ContextOverflowError) as caught:
        await harness.caller.call(harness.rig.service.candidates(OPENAI), Script(overflow(), overflow()))

    assert PROMPT not in str(caught.value)


# -- switches ---------------------------------------------------------------------------------


async def test_disabled_layer_makes_one_attempt_and_lets_the_original_exception_through(build: BuildRig) -> None:
    harness = Harness(build(), policy=ResiliencePolicy(enabled=False))
    original = rate_limited(1.0)
    script = Script(original, "never sent")

    with pytest.raises(ProviderError) as caught:
        await harness.caller.call(two_candidates(harness.rig), script)

    assert caught.value is original
    assert script.providers == ["openai"]
    [failed] = harness.events(CallFailed)
    assert (failed.error_kind, failed.status_code) == ("rate_limited", 429)
    assert harness.events(CallRetried) == [] and harness.events(CallFailedOver) == []


async def test_retry_off_fails_over_without_retrying(build: BuildRig) -> None:
    harness = Harness(build(), policy=ResiliencePolicy(retry=False))
    script = Script(rate_limited(1.0), "answer")

    assert await harness.caller.call(two_candidates(harness.rig), script) == "answer"

    assert script.providers == ["openai", "anthropic"]
    assert harness.sleeps.waits == [] and harness.events(CallRetried) == []


async def test_failover_off_uses_only_the_primary(build: BuildRig) -> None:
    harness = Harness(build(), policy=ResiliencePolicy(failover=False))
    script = Script(not_found(), "never sent")

    with pytest.raises(ModelUnavailableError):
        await harness.caller.call(two_candidates(harness.rig), script)

    assert script.providers == ["openai"]


async def test_role_policy_overrides_the_config_policy(build: BuildRig) -> None:
    config_policy = ResiliencePolicy(retry=False)
    role_policy = ResiliencePolicy(enabled=False)
    rig = build(resilience=config_policy, roles={"interactive": RoleSettings(resilience=role_policy)})
    harness = Harness(rig)

    plain = two_candidates(rig)
    interactive = two_candidates(rig, role="interactive")

    assert [c.resilience for c in plain] == [config_policy, config_policy]
    assert interactive[0].resilience is role_policy
    assert rig.service.resolve(OPENAI, role="interactive").resilience is role_policy
    original = rate_limited(1.0)
    with pytest.raises(ProviderError) as caught:
        await harness.caller.call(interactive, Script(original))
    assert caught.value is original  # the role's layer is off
    script = Script(rate_limited(1.0), "answer")
    assert await harness.caller.call(plain, script) == "answer"
    assert script.providers == ["openai", "anthropic"]  # the config's: no retry, failover


async def test_an_explicit_caller_policy_overrides_the_resolved_one(build: BuildRig) -> None:
    rig = build(resilience=ResiliencePolicy(enabled=False))
    harness = Harness(rig, policy=ResiliencePolicy())
    script = Script(rate_limited(2.0), "answer")

    assert await harness.caller.call(two_candidates(rig), script) == "answer"

    assert script.providers == ["openai", "openai"]
    assert harness.sleeps.waits == [2.0]


async def test_no_candidates_is_an_error(build: BuildRig) -> None:
    harness = Harness(build())

    with pytest.raises(ValueError):
        await harness.caller.call([], Script())
