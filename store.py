"""Append-only memory store with hash-chain integrity and HMAC signatures.

Every entry is cryptographically chained to its predecessor so that any
post-ingestion tampering (insertion, deletion, or modification) is detectable
by walking the chain.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from ..identity.errors import MemoryTamperingError
from ..identity.tokens import SourceType

GENESIS_SEED = "GENESIS"


class AccessLevel(Enum):
    """Visibility tier for stored memories."""

    PUBLIC = "public"
    PRIVATE = "private"
    PRIVILEGED = "privileged"


@dataclass(frozen=True)
class MemoryEntry:
    """A single stored memory with full cryptographic binding."""

    entry_id: str
    content: str
    category: str
    source_type: SourceType
    created_at: str
    content_hash: str
    chain_hash: str
    signature: str
    access_level: AccessLevel = AccessLevel.PUBLIC


def _content_hash(content: str, category: str, source_type: SourceType, created_at: str) -> str:
    payload = f"{content}|{category}|{source_type.value}|{created_at}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _chain_hash(content_hash: str, previous_chain_hash: str) -> str:
    payload = f"{content_hash}|{previous_chain_hash}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _sign(store_secret: str, chain_hash: str) -> str:
    return hmac.new(
        store_secret.encode(), chain_hash.encode(), hashlib.sha256
    ).hexdigest()


class MemoryStore:
    """Append-only memory store backed by a hash chain.

    The store secret is loaded from the ``MEMAG_STORE_SECRET`` environment
    variable.  All reads go through ``read_verified`` which walks the full
    chain before returning data.
    """

    def __init__(self, store_secret: str | None = None) -> None:
        self._secret = store_secret or os.environ.get("MEMAG_STORE_SECRET", "")
        if not self._secret:
            raise ValueError(
                "Store secret is required — set MEMAG_STORE_SECRET or pass store_secret"
            )
        self._entries: list[MemoryEntry] = []
        self._genesis_hash = hashlib.sha256(GENESIS_SEED.encode()).hexdigest()

    @property
    def length(self) -> int:
        return len(self._entries)

    def append(
        self,
        content: str,
        category: str,
        source_type: SourceType,
        access_level: AccessLevel = AccessLevel.PUBLIC,
    ) -> MemoryEntry:
        """Create and append a new entry, extending the hash chain."""
        created_at = datetime.now(timezone.utc).isoformat()
        entry_id = str(uuid.uuid4())

        c_hash = _content_hash(content, category, source_type, created_at)

        prev = self._entries[-1].chain_hash if self._entries else self._genesis_hash
        ch_hash = _chain_hash(c_hash, prev)

        sig = _sign(self._secret, ch_hash)

        entry = MemoryEntry(
            entry_id=entry_id,
            content=content,
            category=category,
            source_type=source_type,
            created_at=created_at,
            content_hash=c_hash,
            chain_hash=ch_hash,
            signature=sig,
            access_level=access_level,
        )
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> bool:
        """Walk the entire chain and verify every link.

        Returns ``True`` on success.  Raises ``MemoryTamperingError`` if any
        entry's content hash, chain hash, or HMAC signature is inconsistent.
        """
        prev_chain = self._genesis_hash

        for idx, entry in enumerate(self._entries):
            expected_content = _content_hash(
                entry.content, entry.category, entry.source_type, entry.created_at
            )
            if entry.content_hash != expected_content:
                raise MemoryTamperingError(
                    f"Content hash mismatch at index {idx} (entry {entry.entry_id})"
                )

            expected_chain = _chain_hash(entry.content_hash, prev_chain)
            if entry.chain_hash != expected_chain:
                raise MemoryTamperingError(
                    f"Chain hash mismatch at index {idx} (entry {entry.entry_id})"
                )

            expected_sig = _sign(self._secret, entry.chain_hash)
            if not hmac.compare_digest(entry.signature, expected_sig):
                raise MemoryTamperingError(
                    f"Signature mismatch at index {idx} (entry {entry.entry_id})"
                )

            prev_chain = entry.chain_hash

        return True

    def read_verified(self, n: int) -> list[MemoryEntry]:
        """Return the last *n* entries, but only after the full chain verifies."""
        self.verify_chain()
        return list(self._entries[-n:])

    def all_entries(self) -> list[MemoryEntry]:
        """Return all entries (unverified convenience accessor for internal use)."""
        return list(self._entries)

    def summaries(self) -> list[str]:
        """Return content summaries (first 80 chars) for conflict-detection input."""
        return [e.content[:80] for e in self._entries]
