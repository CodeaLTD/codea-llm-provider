"""``LLMProviderService.candidates`` (Task 5b Step 1; AC-08.6; GC No implicit failover).

The candidates are the call's primary and its own ``fallbacks``, or one ``config.aliases`` pool:
nothing else is ever tried.
"""

from __future__ import annotations

import pytest
from conftest import BuildRig

from llm_provider import (
    CandidateSkipped,
    ConfigurationError,
    CredentialUnavailable,
    LLMSelection,
    MissingCredentialError,
    Secret,
    StoredCredential,
)
from llm_provider.config import LLMProviderConfig

OPENAI = LLMSelection("openai", "gpt-4o")
OPENAI_MINI = LLMSelection("openai", "gpt-4o-mini")
ANTHROPIC = LLMSelection("anthropic", "claude-sonnet-4-5")
OLLAMA = LLMSelection("ollama", "llama3.1")


def ids(candidates: list) -> list[tuple[str, str]]:
    return [(c.provider, c.model) for c in candidates]


def skips(rig) -> list[tuple[str, str, str | None]]:  # type: ignore[no-untyped-def]
    return [(e.provider, e.reason, e.request_id) for e in rig.sink.events if isinstance(e, CandidateSkipped)]


def test_alias_resolves_in_order_and_skips_candidates_without_credentials(build: BuildRig) -> None:
    rig = build(
        server_keys={"ANTHROPIC_API_KEY": "sk-server-anthropic"},
        aliases={"chat-default": [OPENAI, ANTHROPIC, OLLAMA]},
    )

    candidates = rig.service.candidates("chat-default")

    assert ids(candidates) == [("anthropic", "claude-sonnet-4-5"), ("ollama", "llama3.1")]
    assert skips(rig) == [("openai", "no_credential", None)]


def test_primary_then_call_fallbacks_without_duplicates(build: BuildRig) -> None:
    rig = build()

    candidates = rig.service.candidates(OPENAI, fallbacks=[ANTHROPIC, OPENAI, OPENAI_MINI, ANTHROPIC])

    assert ids(candidates) == [
        ("openai", "gpt-4o"),
        ("anthropic", "claude-sonnet-4-5"),
        ("openai", "gpt-4o-mini"),
    ]


def test_no_failover_without_call_fallbacks_or_an_alias(build: BuildRig) -> None:
    rig = build(aliases={"chat-default": [ANTHROPIC, OLLAMA]})

    assert ids(rig.service.candidates(OPENAI)) == [("openai", "gpt-4o")]


def test_alias_with_call_fallbacks_raises_configuration_error(build: BuildRig) -> None:
    rig = build(aliases={"chat-default": [ANTHROPIC]})

    with pytest.raises(ConfigurationError):
        rig.service.candidates("chat-default", fallbacks=[OLLAMA])


def test_fallback_that_would_use_the_server_key_after_a_user_key_is_skipped_by_default(build: BuildRig) -> None:
    users = {"openai": StoredCredential(Secret("sk-user-openai"))}
    strict = build()
    allowed = build(fallback_may_use_server_key=True)

    kept = strict.service.candidates(OPENAI, fallbacks=[ANTHROPIC, OLLAMA], user_credentials=users)
    widened = allowed.service.candidates(OPENAI, fallbacks=[ANTHROPIC, OLLAMA], user_credentials=users)

    assert ids(kept) == [("openai", "gpt-4o"), ("ollama", "llama3.1")]  # a keyless server uses no server key
    assert skips(strict) == [("anthropic", "would_use_server_key", None)]
    assert ids(widened) == [("openai", "gpt-4o"), ("anthropic", "claude-sonnet-4-5"), ("ollama", "llama3.1")]
    assert kept[0].origin == "user"


def test_a_primary_whose_user_key_is_unusable_still_keeps_server_keys_out(build: BuildRig) -> None:
    rig = build()
    users = {"openai": CredentialUnavailable("no longer decrypts")}

    candidates = rig.service.candidates(OPENAI, fallbacks=[ANTHROPIC, OLLAMA], user_credentials=users)

    assert ids(candidates) == [("ollama", "llama3.1")]
    assert skips(rig) == [("openai", "no_credential", None), ("anthropic", "would_use_server_key", None)]


def test_unknown_alias_raises_configuration_error(build: BuildRig) -> None:
    with pytest.raises(ConfigurationError, match="alias"):
        build().service.candidates("no-such-alias")


def test_nothing_resolvable_raises_the_primarys_error(build: BuildRig) -> None:
    rig = build(server_keys={})

    with pytest.raises(MissingCredentialError) as caught:
        rig.service.candidates(OPENAI, fallbacks=[ANTHROPIC])

    assert caught.value.provider == "openai"


def test_candidates_pass_the_role_and_call_settings_through(build: BuildRig) -> None:
    rig = build()

    [only] = rig.service.candidates(OPENAI, max_tokens=99, params={"temperature": 0.1})

    assert only.max_tokens == 99 and only.params == {"temperature": 0.1}


def test_config_holds_aliases_as_tuples_and_defaults_the_new_fields() -> None:
    config = LLMProviderConfig(default_provider="anthropic", aliases={"pool": [OPENAI, ANTHROPIC]})

    assert config.aliases["pool"] == (OPENAI, ANTHROPIC)
    assert config.fallback_may_use_server_key is False
    assert config.resilience.enabled is True
    with pytest.raises(TypeError):
        config.aliases["other"] = ()  # type: ignore[index]
