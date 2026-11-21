"""``ResiliencePolicy``: whether a failed send is retried, failed over or raised (§Resilience → Policy).

``decide`` is pure. It reads the classified error, how many sends this candidate has had, how long
the request has run and a random source for the jitter, and nothing else.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .kinds import ErrorKind

if TYPE_CHECKING:
    from .classify import ErrorInfo

Action = Literal["retry", "failover", "raise"]

_RETRY_ON = frozenset(
    {
        ErrorKind.rate_limited,
        ErrorKind.overloaded,
        ErrorKind.server_error,
        ErrorKind.timeout,
        ErrorKind.connection,
    }
)
_FAILOVER_ON = _RETRY_ON | {ErrorKind.quota_exhausted, ErrorKind.model_unavailable}


@dataclass(frozen=True)
class Decision:
    """What to do after a failed send. ``wait_seconds`` is the sleep before a retry, else 0."""

    action: Action
    wait_seconds: float = 0.0


@dataclass(frozen=True)
class ResiliencePolicy:
    """The retry and failover rules for one call.

    - ``enabled``, ``retry`` and ``failover`` are the switches (§Resilience → Switching it on and off).
    - ``retry_on`` and ``failover_on`` hold the kinds of the table in §Resilience.
      ``context_overflow`` and ``content_blocked`` have their own flags instead.
    - ``retry_context_overflow_once`` is for ``ResilientCaller.call`` only, where the host can shrink
      its prompt before the second send.
    """

    enabled: bool = True
    retry: bool = True
    failover: bool = True
    max_attempts_per_candidate: int = 3
    max_retry_after_seconds: float = 60.0
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 30.0
    deadline_seconds: float | None = None
    retry_on: frozenset[ErrorKind] = _RETRY_ON
    failover_on: frozenset[ErrorKind] = _FAILOVER_ON
    retry_context_overflow_once: bool = True
    failover_on_context_overflow: bool = True
    failover_on_content_blocked: bool = False

    def decide(self, info: ErrorInfo, *, attempt: int, elapsed: float, rng: random.Random) -> Decision:
        """``attempt`` counts this candidate's sends so far; ``elapsed`` is the request's time in seconds.

        A wait longer than ``max_retry_after_seconds``, or one that would pass the deadline, becomes
        a failover (GC Bounded waiting).
        """
        wait = self._retry_wait(info, attempt, rng)
        if wait is not None and wait <= self.max_retry_after_seconds and not self._past_deadline(elapsed + wait):
            return Decision("retry", wait)
        return Decision("failover") if self._fails_over(info.kind) else Decision("raise")

    def _retry_wait(self, info: ErrorInfo, attempt: int, rng: random.Random) -> float | None:
        """The wait before a retry, or ``None`` when this error is not retried here."""
        if not self.retry or attempt >= self.max_attempts_per_candidate:
            return None
        if info.kind == ErrorKind.context_overflow:
            return 0.0 if self.retry_context_overflow_once and attempt == 1 else None
        if info.kind not in self.retry_on:
            return None
        if info.retry_after_seconds is not None:
            return info.retry_after_seconds
        ceiling = min(self.backoff_max_seconds, self.backoff_base_seconds * 2 ** (attempt - 1))
        return rng.uniform(0.0, ceiling)  # full jitter

    def _past_deadline(self, moment: float) -> bool:
        return self.deadline_seconds is not None and moment > self.deadline_seconds

    def _fails_over(self, kind: ErrorKind) -> bool:
        if not self.failover:
            return False
        if kind == ErrorKind.context_overflow:
            return self.failover_on_context_overflow
        if kind == ErrorKind.content_blocked:
            return self.failover_on_content_blocked
        return kind in self.failover_on
