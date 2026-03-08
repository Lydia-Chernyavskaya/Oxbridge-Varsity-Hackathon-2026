"""Information flow control — prevents side-channel inference via response patterns.

All retrieval responses are padded to fixed-length buckets.  Unprivileged
callers receive summaries only.  "Not found" and "access denied" are
indistinguishable from the caller's perspective.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from ..identity.tokens import SourceType
from .store import AccessLevel, MemoryEntry

PADDING_BUCKETS = (512, 1024, 2048, 4096)


class PrivilegeLevel(IntEnum):
    """Caller privilege tiers derived from SourceType."""

    UNPRIVILEGED = 0
    STANDARD = 1
    PRIVILEGED = 2


SOURCE_PRIVILEGE: dict[SourceType, PrivilegeLevel] = {
    SourceType.EXTERNAL_TOOL: PrivilegeLevel.UNPRIVILEGED,
    SourceType.USER_DIRECT: PrivilegeLevel.STANDARD,
    SourceType.AGENT_INTERNAL: PrivilegeLevel.PRIVILEGED,
}

ACCESS_REQUIRED: dict[AccessLevel, PrivilegeLevel] = {
    AccessLevel.PUBLIC: PrivilegeLevel.UNPRIVILEGED,
    AccessLevel.PRIVATE: PrivilegeLevel.STANDARD,
    AccessLevel.PRIVILEGED: PrivilegeLevel.PRIVILEGED,
}


@dataclass(frozen=True)
class GuardedResponse:
    """Fixed-shape response returned to all callers.

    ``content`` is always padded to a bucket boundary so length-based
    inference is not possible.
    """

    content: str
    found: bool


def _pad_to_bucket(text: str) -> str:
    """Pad *text* to the smallest bucket that fits, using spaces."""
    for bucket in PADDING_BUCKETS:
        if len(text) <= bucket:
            return text.ljust(bucket)
    return text.ljust(PADDING_BUCKETS[-1])


def _summarise(entry: MemoryEntry) -> str:
    """Return a safe summary (truncated content + metadata, no raw content)."""
    snippet = entry.content[:60].replace("\n", " ")
    return f"[{entry.category}] {snippet}..."


_NOT_FOUND = GuardedResponse(content=_pad_to_bucket(""), found=False)


class InfoFlowGuard:
    """Wraps memory retrieval with access control and response padding."""

    def retrieve(
        self,
        entries: list[MemoryEntry],
        caller_source: SourceType,
    ) -> list[GuardedResponse]:
        """Filter and pad *entries* according to *caller_source* privilege.

        Every response — found, not-found, or access-denied — has the same
        shape and is padded to a fixed-length bucket.
        """
        privilege = SOURCE_PRIVILEGE.get(caller_source, PrivilegeLevel.UNPRIVILEGED)

        results: list[GuardedResponse] = []
        for entry in entries:
            required = ACCESS_REQUIRED.get(entry.access_level, PrivilegeLevel.PRIVILEGED)

            if privilege < required:
                results.append(_NOT_FOUND)
                continue

            if privilege <= PrivilegeLevel.UNPRIVILEGED:
                text = _summarise(entry)
            else:
                text = entry.content

            results.append(GuardedResponse(
                content=_pad_to_bucket(text),
                found=True,
            ))

        return results

    def not_found_response(self) -> GuardedResponse:
        """Return the canonical not-found response (identical to access-denied)."""
        return _NOT_FOUND
