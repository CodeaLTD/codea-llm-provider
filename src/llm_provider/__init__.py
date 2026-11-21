"""codea-llm-provider: a framework-agnostic LLM library.

The core is standard library only. Framework adapters live in ``llm_provider.integrations``
and are installed through extras.
"""

__version__ = "0.1.0.dev0"

from .config import LLMProviderConfig
from .credentials import MappingServerCredentials
from .errors import (
    AttemptSummary,
    ConfigurationError,
    ContentBlockedError,
    ContextOverflowError,
    CredentialNotApplicableError,
    LLMCallError,
    LLMProviderError,
    MissingCredentialError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderRequestError,
    ProviderUnavailableError,
    QuotaExhaustedError,
    RateLimitedError,
    UnknownProviderError,
    UserCredentialUnavailableError,
)
from .interfaces import ClientAdapter, ProviderRegistry, ServerCredentials, TelemetrySink
from .registry import InMemoryProviderRegistry
from .secret import Secret
from .service import LLMProviderService
from .telemetry import (
    CallCompleted,
    CallFailed,
    CallFailedOver,
    CallHandle,
    CallRetried,
    CallStarted,
    CandidateSkipped,
    CredentialFallback,
    LLMEvent,
    LoggingSink,
    PendingCalls,
    Telemetry,
    UsageCollector,
    event_name,
    scrub,
)
from .types import (
    OMIT,
    CredentialUnavailable,
    LLMSelection,
    ModelProfile,
    Omit,
    ProviderOption,
    ProviderSpec,
    ResolvedLLM,
    RoleSettings,
    StoredCredential,
    Usage,
)

__all__ = [
    "OMIT",
    "AttemptSummary",
    "CallCompleted",
    "CallFailed",
    "CallFailedOver",
    "CallHandle",
    "CallRetried",
    "CallStarted",
    "CandidateSkipped",
    "ClientAdapter",
    "ConfigurationError",
    "ContentBlockedError",
    "ContextOverflowError",
    "CredentialFallback",
    "CredentialNotApplicableError",
    "CredentialUnavailable",
    "InMemoryProviderRegistry",
    "LLMCallError",
    "LLMEvent",
    "LLMProviderConfig",
    "LLMProviderError",
    "LLMProviderService",
    "LLMSelection",
    "LoggingSink",
    "MappingServerCredentials",
    "MissingCredentialError",
    "ModelProfile",
    "ModelUnavailableError",
    "Omit",
    "PendingCalls",
    "ProviderAuthError",
    "ProviderOption",
    "ProviderRegistry",
    "ProviderRequestError",
    "ProviderSpec",
    "ProviderUnavailableError",
    "QuotaExhaustedError",
    "RateLimitedError",
    "ResolvedLLM",
    "RoleSettings",
    "Secret",
    "ServerCredentials",
    "StoredCredential",
    "Telemetry",
    "TelemetrySink",
    "UnknownProviderError",
    "Usage",
    "UsageCollector",
    "UserCredentialUnavailableError",
    "__version__",
    "event_name",
    "scrub",
]
