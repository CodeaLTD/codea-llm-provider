"""``LLMProviderConfig``: the host's settings for the resolution service (§Resolution rules).

The host builds it from its own settings; the library reads no environment (GC).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

from .errors import ConfigurationError
from .types import LLMSelection, RoleSettings, _freeze, _set

if TYPE_CHECKING:
    from .resilience.policy import ResiliencePolicy

UnavailablePolicy = Literal["raise", "use_server"]
"""What to do with a user key that cannot be used: ``"raise"`` (the default) or fall back to the server key."""


def _default_resilience() -> ResiliencePolicy:
    # Imported here: resilience imports telemetry, which imports the types this module needs first.
    from .resilience.policy import ResiliencePolicy

    return ResiliencePolicy()


@dataclass(frozen=True)
class LLMProviderConfig:
    """``aliases`` name ordered candidate pools (``"chat-default"``) for ``LLMProviderService.candidates``.

    ``fallback_may_use_server_key`` lets a fallback use the server's key after a primary that used
    the user's own. ``resilience`` is the policy for every call whose role sets none.
    """

    default_provider: str
    default_model: str | None = None  # None: the default provider's own default model
    default_base_url: str | None = None  # attaches to the default provider only
    max_tokens: int | None = None
    timeout_seconds: float = 60.0
    default_params: Mapping[str, Any] = field(default_factory=dict)
    roles: Mapping[str, RoleSettings] = field(default_factory=dict)
    on_unavailable_user_credential: UnavailablePolicy = "raise"
    aliases: Mapping[str, Sequence[LLMSelection]] = field(default_factory=dict)
    fallback_may_use_server_key: bool = False
    resilience: ResiliencePolicy = field(default_factory=_default_resilience)

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ConfigurationError(f"timeout_seconds must be more than 0, got {self.timeout_seconds!r}")
        if self.on_unavailable_user_credential not in get_args(UnavailablePolicy):
            raise ConfigurationError(
                f"on_unavailable_user_credential must be one of {get_args(UnavailablePolicy)}, "
                f"got {self.on_unavailable_user_credential!r}"
            )
        _set(self, "default_params", _freeze(self.default_params))
        _set(self, "roles", _freeze(self.roles))
        _set(self, "aliases", _freeze({name: tuple(pool) for name, pool in self.aliases.items()}))
