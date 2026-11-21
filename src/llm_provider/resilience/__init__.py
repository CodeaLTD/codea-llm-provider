"""Resilience: classify a failed call, read its ``Retry-After``, retry it and fail it over (§Resilience).

Plan 07 builds the error kinds, plan 08 the policy and the caller. Plan 10 adds the checked replies.
"""

from .caller import AttemptContext, ResilientCaller
from .classify import Classifier, ErrorInfo, classify_error, kind_for_finish_reason
from .kinds import ErrorKind
from .policy import Decision, ResiliencePolicy
from .retry_after import parse_retry_after

__all__ = [
    "AttemptContext",
    "Classifier",
    "Decision",
    "ErrorInfo",
    "ErrorKind",
    "ResiliencePolicy",
    "ResilientCaller",
    "classify_error",
    "kind_for_finish_reason",
    "parse_retry_after",
]
