"""Errors. Each keeps its fields as attributes and has a neutral message (GC No host vocabulary)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


class LLMProviderError(Exception):
    """Base class for every error this library raises."""


class ConfigurationError(LLMProviderError):
    """The host's configuration cannot serve the call."""


class UnknownProviderError(ConfigurationError):
    def __init__(self, provider_id: str) -> None:
        super().__init__(f"Unknown LLM provider: {provider_id!r}")
        self.provider_id = provider_id


class MissingCredentialError(ConfigurationError):
    def __init__(self, provider: str, display_name: str, credential_key: str) -> None:
        super().__init__(f"No credential for provider {provider!r} ({display_name}): {credential_key!r} is not set")
        self.provider = provider
        self.display_name = display_name
        self.credential_key = credential_key


class UserCredentialUnavailableError(ConfigurationError):
    def __init__(self, provider: str, display_name: str, reason: str) -> None:
        super().__init__(f"The stored credential for provider {provider!r} ({display_name}) cannot be used: {reason}")
        self.provider = provider
        self.display_name = display_name
        self.reason = reason


class CredentialNotApplicableError(LLMProviderError, ValueError):
    """A credential was given for a provider that takes none."""


# -- call errors (§Resilience → Call errors) ------------------------------------------------------


@dataclass(frozen=True)
class AttemptSummary:
    """One send of a request: where it went, how it failed, and the wait before the next send (``None``: no retry)."""

    provider: str
    model: str
    kind: str  # an ErrorKind value
    status_code: int | None
    wait_seconds: float | None


class LLMCallError(LLMProviderError):
    """A model call that failed for good. The class is the last attempt's kind, also after a failover (Decision 17).

    The message is ``ErrorInfo.message``: scrubbed, and with no provider text for ``bad_request``,
    ``unknown`` and ``context_overflow`` (Decision 20). ``__cause__`` is the original exception, and
    ``attempts`` lists every attempt on every candidate.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        provider: str,
        model: str,
        status_code: int | None = None,
        error_code: str | None = None,
        attempts: Sequence[AttemptSummary] = (),
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.error_code = error_code
        self.attempts = tuple(attempts)


class RateLimitedError(LLMCallError):
    """``rate_limited``."""


class QuotaExhaustedError(LLMCallError):
    """``quota_exhausted``."""


class ContextOverflowError(LLMCallError):
    """``context_overflow``."""


class ContentBlockedError(LLMCallError):
    """``content_blocked``: the host can re-prompt."""


class ModelUnavailableError(LLMCallError):
    """``model_unavailable``."""


class ProviderUnavailableError(LLMCallError):
    """``overloaded``, ``server_error``, ``timeout`` or ``connection``."""


class ProviderAuthError(LLMCallError):
    """``auth``."""


class ProviderRequestError(LLMCallError):
    """``bad_request`` or ``unknown``."""
