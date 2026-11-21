"""Events a call emits (§Telemetry).

Every field is on a pinned whitelist: no prompt, reply or tool text, and no key. Error text is
scrubbed (``scrub``) by whoever builds the event.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal

from ..types import Usage

Origin = Literal["user", "server", "placeholder", "none"]
SkipReason = Literal["no_credential", "would_use_server_key", "context_too_small", "unsupported_feature"]


def _now() -> datetime:
    return datetime.now(UTC)


def _no_attrs() -> Mapping[str, Any]:
    return MappingProxyType({})


@dataclass(frozen=True, kw_only=True)
class _Event:
    provider: str
    model: str
    at: datetime = field(default_factory=_now)
    attrs: Mapping[str, Any] = field(default_factory=_no_attrs)


@dataclass(frozen=True, kw_only=True)
class CallStarted(_Event):
    call_id: str
    origin: Origin


@dataclass(frozen=True, kw_only=True)
class CallCompleted(_Event):
    call_id: str
    origin: Origin
    latency_ms: float
    usage: Usage | None
    finish_reason: str | None
    applied: tuple[str, ...] = ()  # what the compatibility layer did; filled from plan 10


@dataclass(frozen=True, kw_only=True)
class CallFailed(_Event):
    call_id: str
    origin: Origin
    latency_ms: float
    error_type: str
    error_message: str  # scrubbed
    error_kind: str | None = None  # an ErrorKind value; set by CallHandle.fail since plan 07
    status_code: int | None = None
    error_code: str | None = None
    usage: Usage | None = None  # set when the provider answered but the reply was rejected


@dataclass(frozen=True, kw_only=True)
class CredentialFallback(_Event):
    reason: str


@dataclass(frozen=True, kw_only=True)
class CallRetried(_Event):
    """The send ``attempt`` of one candidate failed with ``error_kind``; the next comes after ``wait_seconds``."""

    request_id: str
    attempt: int
    error_kind: str
    wait_seconds: float


@dataclass(frozen=True, kw_only=True)
class CallFailedOver(_Event):
    """``provider`` / ``model`` failed with ``error_kind``; the request moves on to ``to_provider`` / ``to_model``."""

    request_id: str
    error_kind: str
    to_provider: str
    to_model: str


@dataclass(frozen=True, kw_only=True)
class CandidateSkipped(_Event):
    """A candidate left out. ``request_id`` is ``None`` when ``LLMProviderService.candidates`` skips it,
    before any request has started."""

    request_id: str | None
    reason: SkipReason


LLMEvent = CallStarted | CallCompleted | CallFailed | CredentialFallback | CallRetried | CallFailedOver | CandidateSkipped

_NAMES: dict[type, str] = {
    CallStarted: "llm_call_started",
    CallCompleted: "llm_call_completed",
    CallFailed: "llm_call_failed",
    CredentialFallback: "llm_credential_fallback",
    CallRetried: "llm_call_retried",
    CallFailedOver: "llm_call_failed_over",
    CandidateSkipped: "llm_candidate_skipped",
}


def event_name(event: LLMEvent) -> str:
    return _NAMES[type(event)]
