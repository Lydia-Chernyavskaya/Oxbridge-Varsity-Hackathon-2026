"""Tests for the hash-chain memory store."""

from __future__ import annotations

import pytest

from memgateway.provenance import ProvenanceTag, SourceType, TrustLevel
from memgateway.secure_memory import MemoryEntry
from memgateway.store import ChainedMemoryStore, MemoryTamperingError

TEST_SECRET = "a" * 64  # 64 hex chars = 32 bytes


def _make_entry(content: str) -> MemoryEntry:
    """Build a minimal MemoryEntry for testing."""
    return MemoryEntry(
        content=content,
        provenance=ProvenanceTag(
            source_type=SourceType.USER_DIRECT,
            trust_level=TrustLevel.HIGH,
            timestamp="2026-01-01T00:00:00+00:00",
            write_id="test-write-id",
        ),
    )


class TestChainedMemoryStore:
    """Hash-chain integrity tests."""

    def test_empty_store_verifies(self):
        store = ChainedMemoryStore(TEST_SECRET)
        assert store.verify_chain() is True

    def test_single_entry_verifies(self):
        store = ChainedMemoryStore(TEST_SECRET)
        store.append(_make_entry("hello world"))
        assert store.verify_chain() is True

    def test_multiple_entries_verify(self):
        store = ChainedMemoryStore(TEST_SECRET)
        for i in range(5):
            store.append(_make_entry(f"memory number {i}"))
        assert store.verify_chain() is True

    def test_tampered_content_detected(self):
        store = ChainedMemoryStore(TEST_SECRET)
        for i in range(3):
            store.append(_make_entry(f"entry {i}"))

        store._entries[1].content = "tampered"

        with pytest.raises(MemoryTamperingError) as exc_info:
            store.verify_chain()
        assert exc_info.value.index == 1

    def test_tampered_chain_hash_detected(self):
        store = ChainedMemoryStore(TEST_SECRET)
        for i in range(3):
            store.append(_make_entry(f"entry {i}"))

        store._entries[0].chain_hash = "deadbeef"

        with pytest.raises(MemoryTamperingError) as exc_info:
            store.verify_chain()
        assert exc_info.value.index == 0

    def test_read_verified_raises_on_tampered_store(self):
        store = ChainedMemoryStore(TEST_SECRET)
        for i in range(3):
            store.append(_make_entry(f"entry {i}"))

        store._entries[1].content = "tampered"

        with pytest.raises(MemoryTamperingError):
            store.read_verified()

    def test_read_verified_returns_last_n(self):
        store = ChainedMemoryStore(TEST_SECRET)
        for i in range(5):
            store.append(_make_entry(f"memory {i}"))

        result = store.read_verified(n=2)
        assert len(result) == 2
        assert result[0].content == "memory 3"
        assert result[1].content == "memory 4"

    def test_chain_is_order_dependent(self):
        store = ChainedMemoryStore(TEST_SECRET)
        store.append(_make_entry("A"))
        store.append(_make_entry("B"))

        store._entries[0], store._entries[1] = store._entries[1], store._entries[0]

        with pytest.raises(MemoryTamperingError):
            store.verify_chain()
