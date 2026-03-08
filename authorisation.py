"""Authorisation layer — category restrictions and sliding-window rate limiting.

Authentication proves *who*; this module bounds *what they may do*.
Every write is checked against per-source-type category and rate policies.
Violations are hard rejections (never silent downgrades).
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..identity.tokens import SourceType

log = logging.getLogger(__name__)


class AuthorisationError(Exception):
    """A write was rejected by authorisation policy."""


@dataclass(frozen=True)
class SourcePolicy:
    """Per-source-type write constraints."""

    permitted_categories: frozenset[str]
    rate_limit_per_hour: int
    requires_secondary_approval: bool = False


POLICIES: dict[SourceType, SourcePolicy] = {
    SourceType.USER_DIRECT: SourcePolicy(
        permitted_categories=frozenset({"personal", "general"}),
        rate_limit_per_hour=100,
    ),
    SourceType.AGENT_INTERNAL: SourcePolicy(
        permitted_categories=frozenset({"work", "general"}),
        rate_limit_per_hour=500,
    ),
    SourceType.EXTERNAL_TOOL: SourcePolicy(
        permitted_categories=frozenset({"general"}),
        rate_limit_per_hour=50,
        requires_secondary_approval=True,
    ),
}


class RateLimiter(ABC):
    """Abstract sliding-window rate limiter (Redis-compatible interface)."""

    @abstractmethod
    def allow(self, key: str, limit: int, window_seconds: int) -> bool:
        """Return True if the request is within the rate limit."""

    @abstractmethod
    def current_count(self, key: str, window_seconds: int) -> int:
        """Return the number of requests in the current window."""


class InMemoryRateLimiter(RateLimiter):
    """In-memory sliding-window rate limiter backed by a list of timestamps."""

    def __init__(self) -> None:
        self._windows: dict[str, list[float]] = {}

    def _prune(self, key: str, window_seconds: int) -> None:
        cutoff = time.time() - window_seconds
        if key in self._windows:
            self._windows[key] = [
                t for t in self._windows[key] if t > cutoff
            ]

    def allow(self, key: str, limit: int, window_seconds: int) -> bool:
        self._prune(key, window_seconds)
        timestamps = self._windows.setdefault(key, [])
        if len(timestamps) >= limit:
            return False
        timestamps.append(time.time())
        return True

    def current_count(self, key: str, window_seconds: int) -> int:
        self._prune(key, window_seconds)
        return len(self._windows.get(key, []))


class AuthorisationPolicy:
    """Enforces per-source category restrictions and rate limits."""

    WINDOW_SECONDS = 3600

    def __init__(self, rate_limiter: RateLimiter | None = None) -> None:
        self._limiter = rate_limiter or InMemoryRateLimiter()

    def check(
        self,
        source_type: SourceType,
        category: str,
        *,
        secondary_approval: bool = False,
    ) -> None:
        """Authorise a write or raise ``AuthorisationError``.

        Parameters
        ----------
        source_type:
            Verified caller identity.
        category:
            Categorisation result from the LLM.
        secondary_approval:
            Whether secondary approval has been granted (required for
            EXTERNAL_TOOL writes).
        """
        policy = POLICIES.get(source_type)
        if policy is None:
            raise AuthorisationError(f"No policy defined for {source_type.value}")

        if category not in policy.permitted_categories:
            log.warning(
                "Authorisation rejected: %s attempted category '%s' "
                "(permitted: %s)",
                source_type.value,
                category,
                policy.permitted_categories,
            )
            raise AuthorisationError(
                f"{source_type.value} is not permitted to write category '{category}' "
                f"(allowed: {sorted(policy.permitted_categories)})"
            )

        if policy.requires_secondary_approval and not secondary_approval:
            log.warning(
                "Authorisation rejected: %s requires secondary approval",
                source_type.value,
            )
            raise AuthorisationError(
                f"{source_type.value} requires secondary approval for writes"
            )

        rate_key = f"write:{source_type.value}"
        if not self._limiter.allow(
            rate_key, policy.rate_limit_per_hour, self.WINDOW_SECONDS
        ):
            log.warning(
                "Rate limit exceeded for %s (%d/hr)",
                source_type.value,
                policy.rate_limit_per_hour,
            )
            raise AuthorisationError(
                f"Rate limit exceeded for {source_type.value} "
                f"({policy.rate_limit_per_hour}/hr)"
            )
