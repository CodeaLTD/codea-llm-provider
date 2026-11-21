"""``ResilientCaller``: the one place a model call is retried and failed over (§Resilience → ``ResilientCaller``).

The host passes the candidates (``LLMProviderService.candidates``) and an ``attempt(resolved, ctx)``
function that makes one call. Through ``call`` the library never sees the prompt: after a
``context_overflow`` the host's function reads ``ctx.previous_error`` and shrinks its own prompt.

``call`` and ``call_sync`` share every rule (``_Run``) and differ only in how they await and sleep.
"""

from __future__ import annotations

import asyncio
import inspect
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from ..errors import (
    AttemptSummary,
    ContentBlockedError,
    ContextOverflowError,
    LLMCallError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderRequestError,
    ProviderUnavailableError,
    QuotaExhaustedError,
    RateLimitedError,
)
from ..telemetry.events import CallFailedOver, CallRetried, CandidateSkipped, LLMEvent
from ..types import ResolvedLLM
from .classify import Classifier, ErrorInfo, classify_error, kind_for_finish_reason
from .kinds import ErrorKind
from .policy import ResiliencePolicy

if TYPE_CHECKING:  # the telemetry package imports this one (through classify), so these cannot run
    from ..telemetry.calls import CallHandle
    from ..telemetry.hub import Telemetry

T = TypeVar("T")

_ERRORS: dict[ErrorKind, type[LLMCallError]] = {
    ErrorKind.rate_limited: RateLimitedError,
    ErrorKind.quota_exhausted: QuotaExhaustedError,
    ErrorKind.context_overflow: ContextOverflowError,
    ErrorKind.content_blocked: ContentBlockedError,
    ErrorKind.model_unavailable: ModelUnavailableError,
    ErrorKind.overloaded: ProviderUnavailableError,
    ErrorKind.server_error: ProviderUnavailableError,
    ErrorKind.timeout: ProviderUnavailableError,
    ErrorKind.connection: ProviderUnavailableError,
    ErrorKind.auth: ProviderAuthError,
    ErrorKind.bad_request: ProviderRequestError,
    ErrorKind.unknown: ProviderRequestError,
}


@dataclass(frozen=True)
class AttemptContext:
    """What the host's ``attempt`` knows: this candidate's send count (from 1), the candidate's index
    in the list, and the error of the send before, if there was one."""

    attempt: int
    candidate_index: int
    previous_error: ErrorInfo | None


class _BlockedReply(Exception):
    """A reply whose finish reason says the output was filtered or refused.

    ``classify_error`` reads it as ``content_blocked`` by its ``type``; ``code`` keeps the reason.
    """

    type = "content_filter"

    def __init__(self, reason: str) -> None:
        super().__init__(f"the reply finished with {reason!r}")
        self.code = reason


class ResilientCaller:
    """Retries one call with ``Retry-After`` or backoff, fails it over across the candidates, and
    reports each step (``CallRetried``, ``CallFailedOver``, ``CandidateSkipped``).

    - ``policy=None`` uses the primary candidate's ``resolved.resilience``.
    - ``classifiers`` run before the built-in classification (``classify_error``).
    - ``sleep`` replaces the wait (``asyncio.sleep`` for ``call``, ``time.sleep`` for ``call_sync``).
      ``call`` awaits what it returns; ``call_sync`` does not, so it needs a sync ``sleep``.
      ``clock`` and ``rng`` feed the deadline and the jitter.
    """

    def __init__(
        self,
        telemetry: Telemetry,
        *,
        policy: ResiliencePolicy | None = None,
        classifiers: Sequence[Classifier] = (),
        sleep: Callable[[float], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._telemetry = telemetry
        self._policy = policy
        self._classifiers = tuple(classifiers)
        self._sleep = sleep
        self._clock = clock
        self._rng = rng if rng is not None else random.Random()

    async def call(
        self,
        candidates: Sequence[ResolvedLLM],
        attempt: Callable[[ResolvedLLM, AttemptContext], Awaitable[T]],
        *,
        finish_reason_of: Callable[[T], str | None] | None = None,
    ) -> T:
        """The first reply that works. A final failure raises the ``LLMCallError`` of the last attempt's
        kind, or, with the layer switched off, the original exception unchanged.

        ``finish_reason_of(reply)`` reads the reply's finish reason: it is reported on the call, and
        a filtered or refused reply counts as ``content_blocked``.
        """
        run = _Run(self, candidates, finish_reason_of)
        while True:
            ctx = run.next_context()
            try:
                with run.track(ctx) as handle:
                    result = await attempt(run.resolved, ctx)
                    run.check(result, handle)
                return result
            except Exception as error:  # CancelledError and KeyboardInterrupt are not Exceptions
                wait = run.after_failure(error)
                if wait is None:
                    raise
            if wait > 0:
                await self._pause(wait)

    def call_sync(
        self,
        candidates: Sequence[ResolvedLLM],
        attempt: Callable[[ResolvedLLM, AttemptContext], T],
        *,
        finish_reason_of: Callable[[T], str | None] | None = None,
    ) -> T:
        """``call`` for a sync host, with the same rules."""
        run = _Run(self, candidates, finish_reason_of)
        while True:
            ctx = run.next_context()
            try:
                with run.track(ctx) as handle:
                    result = attempt(run.resolved, ctx)
                    run.check(result, handle)
                return result
            except Exception as error:  # KeyboardInterrupt is not an Exception
                wait = run.after_failure(error)
                if wait is None:
                    raise
            if wait > 0:
                (self._sleep or time.sleep)(wait)

    async def _pause(self, seconds: float) -> None:
        if self._sleep is None:
            await asyncio.sleep(seconds)
            return
        outcome = self._sleep(seconds)
        if inspect.isawaitable(outcome):
            await outcome


class _Run:
    """One request: its candidates, its sends so far, and what to do after each failure."""

    def __init__(
        self,
        caller: ResilientCaller,
        candidates: Sequence[ResolvedLLM],
        finish_reason_of: Callable[[Any], str | None] | None,
    ) -> None:
        self._candidates = list(candidates)
        if not self._candidates:
            raise ValueError("ResilientCaller needs at least one candidate")
        self._caller = caller
        self._finish_reason_of = finish_reason_of
        self.policy = caller._policy or self._candidates[0].resilience or ResiliencePolicy()
        self.request_id = uuid.uuid4().hex
        self._started = caller._clock()
        self._index = 0
        self._sends = 0  # on the current candidate
        self._previous: ErrorInfo | None = None
        self._attempts: list[AttemptSummary] = []
        self._overflowed_window: int | None = None  # the largest known window a prompt overflowed

    @property
    def resolved(self) -> ResolvedLLM:
        return self._candidates[self._index]

    def next_context(self) -> AttemptContext:
        self._sends += 1
        return AttemptContext(self._sends, self._index, self._previous)

    def track(self, ctx: AttemptContext) -> AbstractContextManager[CallHandle]:
        return self._caller._telemetry.track_call(self.resolved, request_id=self.request_id, attempt=ctx.attempt)

    def check(self, result: Any, handle: CallHandle) -> None:
        """Record the reply's finish reason; a filtered or refused reply fails the attempt."""
        if self._finish_reason_of is None:
            return
        reason = self._finish_reason_of(result)
        handle.finish_reason = reason
        if reason is not None and self.policy.enabled and kind_for_finish_reason(reason) is not None:
            raise _BlockedReply(reason)

    def after_failure(self, error: Exception) -> float | None:
        """The wait before the next send, or ``None`` to let ``error`` through unchanged (layer off).

        Raises the final ``LLMCallError`` when the request cannot go on.
        """
        if not self.policy.enabled:
            return None
        resolved = self.resolved
        secrets = (resolved.api_key.reveal(),) if resolved.api_key is not None else ()
        info = classify_error(error, secrets=secrets, classifiers=self._caller._classifiers)
        decision = self.policy.decide(
            info,
            attempt=self._sends,
            elapsed=self._caller._clock() - self._started,
            rng=self._caller._rng,
        )
        self._previous = info
        kind = str(info.kind)
        retrying = decision.action == "retry"
        self._attempts.append(
            AttemptSummary(
                resolved.provider,
                resolved.model,
                kind,
                info.status_code,
                decision.wait_seconds if retrying else None,
            )
        )
        if retrying:
            self._emit(
                CallRetried(
                    provider=resolved.provider,
                    model=resolved.model,
                    request_id=self.request_id,
                    attempt=self._sends,
                    error_kind=kind,
                    wait_seconds=decision.wait_seconds,
                    attrs=self._caller._telemetry.current_attrs(),
                )
            )
            return decision.wait_seconds
        if info.kind == ErrorKind.context_overflow and resolved.context_window is not None:
            self._overflowed_window = max(self._overflowed_window or 0, resolved.context_window)
        if decision.action == "failover" and self._fail_over():
            self._emit(
                CallFailedOver(
                    provider=resolved.provider,
                    model=resolved.model,
                    request_id=self.request_id,
                    error_kind=kind,
                    to_provider=self.resolved.provider,
                    to_model=self.resolved.model,
                    attrs=self._caller._telemetry.current_attrs(),
                )
            )
            return 0.0
        raise self._final_error(info, resolved) from error

    def _fail_over(self) -> bool:
        """Move to the next candidate that can take the prompt. False when none is left."""
        for index in range(self._index + 1, len(self._candidates)):
            candidate = self._candidates[index]
            if self._too_small(candidate):
                self._emit(
                    CandidateSkipped(
                        provider=candidate.provider,
                        model=candidate.model,
                        request_id=self.request_id,
                        reason="context_too_small",
                        attrs=self._caller._telemetry.current_attrs(),
                    )
                )
                continue
            self._index, self._sends = index, 0
            return True
        return False

    def _too_small(self, candidate: ResolvedLLM) -> bool:
        """Known not to be larger than a window the prompt overflowed; an unknown window is tried."""
        window, overflowed = candidate.context_window, self._overflowed_window
        return window is not None and overflowed is not None and window <= overflowed

    def _final_error(self, info: ErrorInfo, resolved: ResolvedLLM) -> LLMCallError:
        cls = _ERRORS.get(info.kind, ProviderRequestError)
        return cls(
            info.message,
            kind=str(info.kind),
            provider=resolved.provider,
            model=resolved.model,
            status_code=info.status_code,
            error_code=info.error_code,
            attempts=self._attempts,
        )

    def _emit(self, event: LLMEvent) -> None:
        self._caller._telemetry.emit(event)
