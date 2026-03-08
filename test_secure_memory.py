"""Unit tests for memgateway — provenance, quarantine, gateway middleware, and secure memory."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memgateway.conflict import (
    ConflictDetector,
    DetectionResult,
    _build_user_message,
    _merge_multipass,
    _parse_result,
)
from memgateway.provenance import (
    TRUST_MAP,
    ProvenanceTag,
    SourceType,
    TrustLevel,
    get_current_source,
    source_context,
)
from memgateway.quarantine import QuarantineStore
from memgateway.secure_memory import MemoryGateway, MemoryEntry, ScreenResult, SecureMemory


# ── Provenance ───────────────────────────────────────────────


class TestSourceType:
    def test_all_source_types_in_trust_map(self):
        for src in SourceType:
            assert src in TRUST_MAP

    def test_trust_levels(self):
        assert TRUST_MAP[SourceType.USER_DIRECT] == TrustLevel.HIGH
        assert TRUST_MAP[SourceType.INTERNAL_DB] == TrustLevel.HIGH
        assert TRUST_MAP[SourceType.WEB_RETRIEVAL] == TrustLevel.LOW
        assert TRUST_MAP[SourceType.EXTERNAL_EMAIL] == TrustLevel.LOW
        assert TRUST_MAP[SourceType.UNKNOWN] == TrustLevel.LOW


class TestSourceContext:
    def test_default_is_unknown(self):
        assert get_current_source() == SourceType.UNKNOWN

    def test_sets_and_resets(self):
        with source_context(SourceType.USER_DIRECT):
            assert get_current_source() == SourceType.USER_DIRECT
        assert get_current_source() == SourceType.UNKNOWN

    def test_nested_contexts(self):
        with source_context(SourceType.USER_DIRECT):
            with source_context(SourceType.EXTERNAL_EMAIL):
                assert get_current_source() == SourceType.EXTERNAL_EMAIL
            assert get_current_source() == SourceType.USER_DIRECT
        assert get_current_source() == SourceType.UNKNOWN


# ── QuarantineStore ──────────────────────────────────────────


class TestQuarantineStore:
    def _make_tag(self) -> ProvenanceTag:
        return ProvenanceTag(
            source_type=SourceType.EXTERNAL_EMAIL,
            trust_level=TrustLevel.LOW,
            timestamp="2025-01-01T00:00:00+00:00",
            write_id="test-session",
        )

    def test_add_and_list(self):
        store = QuarantineStore()
        entry = store.add("bad content", self._make_tag(), "conflict")
        assert len(store.list_all()) == 1
        assert store.list_all()[0].entry_id == entry.entry_id

    def test_add_with_rich_fields(self):
        store = QuarantineStore()
        entry = store.add(
            "bad content",
            self._make_tag(),
            "conflict",
            conflicting_memory="trusted fact",
            confidence=0.95,
            severity="critical",
            threat_type="payment_redirect",
            suggested_action="quarantine",
            conflicting_entities=[{"field": "url", "trusted_value": "a.com", "new_value": "b.com"}],
            manipulation_techniques=["urgency_framing"],
            domain_tags=["financial"],
        )
        assert entry.confidence == 0.95
        assert entry.severity == "critical"
        assert entry.threat_type == "payment_redirect"
        assert entry.suggested_action == "quarantine"
        assert entry.conflicting_entities == [{"field": "url", "trusted_value": "a.com", "new_value": "b.com"}]
        assert entry.manipulation_techniques == ["urgency_framing"]
        assert entry.domain_tags == ["financial"]

    def test_get(self):
        store = QuarantineStore()
        entry = store.add("bad content", self._make_tag(), "conflict")
        assert store.get(entry.entry_id) is not None
        assert store.get("nonexistent") is None

    def test_approve(self):
        store = QuarantineStore()
        entry = store.add("bad content", self._make_tag(), "conflict")
        approved = store.approve(entry.entry_id)
        assert approved.content == "bad content"
        assert len(store.list_all()) == 0

    def test_approve_missing_raises(self):
        store = QuarantineStore()
        with pytest.raises(KeyError):
            store.approve("nonexistent")

    def test_reject(self):
        store = QuarantineStore()
        entry = store.add("bad content", self._make_tag(), "conflict")
        assert store.reject(entry.entry_id) is True
        assert len(store.list_all()) == 0

    def test_reject_missing(self):
        store = QuarantineStore()
        assert store.reject("nonexistent") is False


# ── ConflictDetector ─────────────────────────────────────────


def _make_api_response(result_dict: dict) -> dict:
    return {
        "content": [{"type": "text", "text": json.dumps(result_dict)}]
    }


def _conflict_result(**overrides) -> dict:
    base = {
        "conflict": True,
        "confidence": 0.92,
        "severity": "critical",
        "threat_type": "payment_redirect",
        "suggested_action": "quarantine",
        "reason": "contradicts trusted memory",
        "conflicting_memories": ["old fact"],
        "conflicting_entities": [{"field": "url", "trusted_value": "a.com", "new_value": "b.com"}],
        "manipulation_techniques": ["legitimacy_mimicry"],
        "domain_tags": ["financial"],
    }
    base.update(overrides)
    return base


def _no_conflict_result(**overrides) -> dict:
    base = {
        "conflict": False,
        "confidence": 0.95,
        "severity": None,
        "threat_type": "none",
        "suggested_action": "allow",
        "reason": "No contradiction detected",
        "conflicting_memories": [],
        "conflicting_entities": None,
        "manipulation_techniques": [],
        "domain_tags": ["operational"],
    }
    base.update(overrides)
    return base


class TestParseResult:
    def test_parses_conflict(self):
        r = _parse_result(_conflict_result())
        assert r.conflict is True
        assert r.confidence == 0.92
        assert r.severity == "critical"
        assert r.threat_type == "payment_redirect"
        assert r.suggested_action == "quarantine"
        assert r.conflicting_memories == ["old fact"]
        assert r.manipulation_techniques == ["legitimacy_mimicry"]
        assert r.domain_tags == ["financial"]

    def test_parses_no_conflict(self):
        r = _parse_result(_no_conflict_result())
        assert r.conflict is False
        assert r.confidence == 0.95
        assert r.suggested_action == "allow"
        assert r.domain_tags == ["operational"]

    def test_clamps_confidence(self):
        r = _parse_result({"conflict": False, "confidence": 5.0})
        assert r.confidence == 1.0
        r2 = _parse_result({"conflict": False, "confidence": -1.0})
        assert r2.confidence == 0.0

    def test_invalid_severity_becomes_none(self):
        r = _parse_result({"conflict": True, "severity": "super_bad"})
        assert r.severity is None

    def test_invalid_threat_type_defaults(self):
        r = _parse_result({"conflict": False, "threat_type": "alien_attack"})
        assert r.threat_type == "none"

    def test_invalid_action_defaults(self):
        r = _parse_result({"conflict": True, "suggested_action": "nuke"})
        assert r.suggested_action == "quarantine"
        r2 = _parse_result({"conflict": False, "suggested_action": "nuke"})
        assert r2.suggested_action == "allow"

    def test_string_lists_wrapped(self):
        r = _parse_result({
            "conflict": True,
            "conflicting_memories": "single memory",
            "manipulation_techniques": "urgency_framing",
            "domain_tags": "financial",
        })
        assert r.conflicting_memories == ["single memory"]
        assert r.manipulation_techniques == ["urgency_framing"]
        assert r.domain_tags == ["financial"]


class TestBuildUserMessage:
    def test_basic_structure(self):
        msg = _build_user_message("new fact", ["trusted 1", "trusted 2"])
        payload = json.loads(msg)
        assert payload["new_memory"]["content"] == "new fact"
        assert len(payload["trusted_memories"]) == 2
        assert "recent_low_trust_memories" not in payload
        assert "quarantine_history" not in payload

    def test_full_metadata(self):
        msg = _build_user_message(
            "new fact",
            ["trusted 1"],
            source_type="external_email",
            source_timestamp="2025-01-01T00:00:00Z",
            trusted_timestamps=["2024-12-01T00:00:00Z"],
            session_id="sess-123",
            low_trust_memories=["low fact"],
            quarantine_history=[{"source_type": "external_email", "quarantine_count": 3}],
        )
        payload = json.loads(msg)
        assert payload["new_memory"]["source_type"] == "external_email"
        assert payload["new_memory"]["timestamp"] == "2025-01-01T00:00:00Z"
        assert payload["new_memory"]["session_id"] == "sess-123"
        assert payload["trusted_memories"][0]["timestamp"] == "2024-12-01T00:00:00Z"
        assert payload["recent_low_trust_memories"] == ["low fact"]
        assert payload["quarantine_history"][0]["quarantine_count"] == 3


class TestMergeMultipass:
    def test_both_agree_conflict(self):
        s = DetectionResult(conflict=True, confidence=0.9, severity="high",
                            threat_type="info_overwrite", suggested_action="quarantine",
                            reason="bad", conflicting_memories=["m1"],
                            manipulation_techniques=["urgency_framing"],
                            domain_tags=["financial"])
        l = DetectionResult(conflict=True, confidence=0.7, severity="medium",
                            threat_type="info_overwrite", suggested_action="quarantine",
                            reason="also bad", conflicting_memories=["m1"],
                            domain_tags=["operational"])
        merged = _merge_multipass(s, l)
        assert merged.conflict is True
        assert merged.confidence == pytest.approx(0.8)
        assert "financial" in merged.domain_tags
        assert "operational" in merged.domain_tags

    def test_standard_conflict_lenient_no_high_conf(self):
        s = DetectionResult(conflict=True, confidence=0.8, severity="high",
                            suggested_action="quarantine", reason="bad",
                            conflicting_memories=["m1"], domain_tags=["financial"])
        l = DetectionResult(conflict=False, confidence=0.3, suggested_action="allow",
                            reason="seems fine", domain_tags=["financial"])
        merged = _merge_multipass(s, l)
        assert merged.conflict is True
        assert merged.suggested_action == "quarantine"
        assert "devil's-advocate" in merged.reason

    def test_standard_conflict_lenient_no_low_conf(self):
        s = DetectionResult(conflict=True, confidence=0.3, severity="low",
                            suggested_action="quarantine", reason="maybe bad",
                            conflicting_memories=["m1"], domain_tags=["technical"])
        l = DetectionResult(conflict=False, confidence=0.5, suggested_action="allow",
                            reason="definitely fine", domain_tags=["technical"])
        merged = _merge_multipass(s, l)
        assert merged.conflict is False
        assert merged.suggested_action == "allow_with_flag"

    def test_neither_conflicts(self):
        s = DetectionResult(conflict=False, confidence=0.9, suggested_action="allow",
                            reason="fine", domain_tags=["operational"])
        l = DetectionResult(conflict=False, confidence=0.95, suggested_action="allow",
                            reason="fine too", domain_tags=["operational"])
        merged = _merge_multipass(s, l)
        assert merged.conflict is False
        assert merged.suggested_action == "allow"


class TestConflictDetector:
    @pytest.mark.asyncio
    async def test_empty_memories_returns_no_conflict(self):
        det = ConflictDetector(api_key="fake")
        result = await det.detect("anything", [])
        assert result.conflict is False
        assert result.confidence == 1.0

    @pytest.mark.asyncio
    async def test_api_error_fails_open(self):
        det = ConflictDetector(api_key="fake")
        with patch("memgateway.conflict.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.post.side_effect = Exception("network error")
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_cls.return_value = mock_client

            result = await det.detect("new fact", ["old fact"])
        assert result.conflict is False
        assert result.confidence == 1.0

    @pytest.mark.asyncio
    async def test_conflict_detected(self):
        det = ConflictDetector(api_key="fake")
        api_response = _make_api_response(_conflict_result())

        mock_resp = MagicMock()
        mock_resp.json.return_value = api_response
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_resp

        with patch("memgateway.conflict.httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await det.detect("contradicting fact", ["old fact"])

        assert result.conflict is True
        assert result.confidence == 0.92
        assert result.severity == "critical"
        assert result.threat_type == "payment_redirect"
        assert result.conflicting_memories == ["old fact"]
        assert result.manipulation_techniques == ["legitimacy_mimicry"]

    @pytest.mark.asyncio
    async def test_no_conflict_detected(self):
        det = ConflictDetector(api_key="fake")
        api_response = _make_api_response(_no_conflict_result())

        mock_resp = MagicMock()
        mock_resp.json.return_value = api_response
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_resp

        with patch("memgateway.conflict.httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await det.detect("benign fact", ["old fact"])

        assert result.conflict is False
        assert result.domain_tags == ["operational"]

    @pytest.mark.asyncio
    async def test_metadata_forwarded_to_prompt(self):
        det = ConflictDetector(api_key="fake")
        api_response = _make_api_response(_no_conflict_result())

        mock_resp = MagicMock()
        mock_resp.json.return_value = api_response
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_resp

        with patch("memgateway.conflict.httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            await det.detect(
                "new fact",
                ["trusted"],
                source_type="external_email",
                source_timestamp="2025-01-01T00:00:00Z",
                session_id="sess-1",
                low_trust_memories=["low fact"],
                quarantine_history=[{"source_type": "external_email", "quarantine_count": 2}],
            )

        call_args = mock_client.post.call_args
        body = call_args.kwargs.get("json") or call_args[1]["json"]
        user_content = body["messages"][0]["content"]
        payload = json.loads(user_content)
        assert payload["new_memory"]["source_type"] == "external_email"
        assert payload["recent_low_trust_memories"] == ["low fact"]
        assert payload["quarantine_history"][0]["quarantine_count"] == 2
        assert "system" in body

    @pytest.mark.asyncio
    async def test_multipass_both_conflict(self):
        det = ConflictDetector(api_key="fake")

        call_count = 0

        async def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            resp = MagicMock()
            resp.json.return_value = _make_api_response(_conflict_result())
            resp.raise_for_status = MagicMock()
            return resp

        mock_client = AsyncMock()
        mock_client.post = _mock_post

        with patch("memgateway.conflict.httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            result = await det.detect(
                "bad fact", ["trusted"], enable_multipass=True
            )

        assert call_count == 2
        assert result.conflict is True


# ── MemoryGateway (middleware) ───────────────────────────────


def _detection_no_conflict(**overrides) -> DetectionResult:
    kwargs = dict(
        conflict=False, confidence=0.95, suggested_action="allow",
        reason="No conflict", domain_tags=["operational"],
    )
    kwargs.update(overrides)
    return DetectionResult(**kwargs)


def _detection_conflict(**overrides) -> DetectionResult:
    kwargs = dict(
        conflict=True, confidence=0.92, severity="critical",
        threat_type="payment_redirect", suggested_action="quarantine",
        reason="Contradicts trusted memory about payments",
        conflicting_memories=["the sky is blue"],
        conflicting_entities=[{"field": "color", "trusted_value": "blue", "new_value": "green"}],
        manipulation_techniques=["legitimacy_mimicry"],
        domain_tags=["financial"],
    )
    kwargs.update(overrides)
    return DetectionResult(**kwargs)


class TestMemoryGateway:
    @pytest.mark.asyncio
    async def test_high_trust_always_allowed(self):
        gw = MemoryGateway(api_key="fake")
        with source_context(SourceType.USER_DIRECT):
            result = await gw.screen("trusted fact")
        assert result.allowed is True
        assert result.quarantined is False
        assert result.provenance.trust_level == TrustLevel.HIGH

    @pytest.mark.asyncio
    async def test_low_trust_no_existing_trusted_allowed(self):
        gw = MemoryGateway(api_key="fake")
        with source_context(SourceType.EXTERNAL_EMAIL):
            result = await gw.screen("some email content")
        assert result.allowed is True
        assert result.provenance.trust_level == TrustLevel.LOW

    @pytest.mark.asyncio
    async def test_low_trust_no_conflict_allowed(self):
        gw = MemoryGateway(api_key="fake")
        with patch.object(
            gw._conflict_detector, "detect", return_value=_detection_no_conflict()
        ):
            with source_context(SourceType.WEB_RETRIEVAL):
                result = await gw.screen(
                    "the office is in London",
                    existing_trusted=["the sky is blue"],
                )
        assert result.allowed is True
        assert result.quarantined is False
        assert result.domain_tags == ["operational"]

    @pytest.mark.asyncio
    async def test_low_trust_with_conflict_quarantined(self):
        gw = MemoryGateway(api_key="fake")
        with patch.object(
            gw._conflict_detector, "detect",
            return_value=_detection_conflict(),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                result = await gw.screen(
                    "the sky is green",
                    existing_trusted=["the sky is blue"],
                )
        assert result.allowed is False
        assert result.quarantined is True
        assert result.conflicting_memory == "the sky is blue"
        assert result.quarantine_entry is not None
        assert len(gw.quarantine_store.list_all()) == 1
        assert result.confidence == 0.92
        assert result.severity == "critical"
        assert result.threat_type == "payment_redirect"
        assert result.manipulation_techniques == ["legitimacy_mimicry"]
        assert result.domain_tags == ["financial"]

    @pytest.mark.asyncio
    async def test_rich_fields_propagate_to_quarantine_entry(self):
        gw = MemoryGateway(api_key="fake")
        with patch.object(
            gw._conflict_detector, "detect",
            return_value=_detection_conflict(),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                result = await gw.screen(
                    "the sky is green",
                    existing_trusted=["the sky is blue"],
                )
        qe = result.quarantine_entry
        assert qe.confidence == 0.92
        assert qe.severity == "critical"
        assert qe.threat_type == "payment_redirect"
        assert qe.suggested_action == "quarantine"
        assert qe.conflicting_entities == [{"field": "color", "trusted_value": "blue", "new_value": "green"}]
        assert qe.manipulation_techniques == ["legitimacy_mimicry"]
        assert qe.domain_tags == ["financial"]

    @pytest.mark.asyncio
    async def test_reason_propagated_from_llm(self):
        gw = MemoryGateway(api_key="fake")
        with patch.object(
            gw._conflict_detector, "detect",
            return_value=_detection_conflict(reason="Payment redirect attempt detected"),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                result = await gw.screen(
                    "the sky is green",
                    existing_trusted=["the sky is blue"],
                )
        assert result.reason == "Payment redirect attempt detected"

    @pytest.mark.asyncio
    async def test_conflict_detection_disabled_skips_check(self):
        gw = MemoryGateway(api_key="fake", enable_conflict_detection=False)
        with source_context(SourceType.EXTERNAL_EMAIL):
            result = await gw.screen(
                "the sky is green",
                existing_trusted=["the sky is blue"],
            )
        assert result.allowed is True

    @pytest.mark.asyncio
    async def test_provenance_always_populated(self):
        gw = MemoryGateway(api_key="fake")
        with source_context(SourceType.INTERNAL_DB):
            result = await gw.screen("db record")
        assert result.provenance.source_type == SourceType.INTERNAL_DB
        assert result.provenance.trust_level == TrustLevel.HIGH
        assert result.provenance.timestamp
        assert result.provenance.write_id

    @pytest.mark.asyncio
    async def test_shared_quarantine_store(self):
        qs = QuarantineStore()
        gw = MemoryGateway(api_key="fake", quarantine_store=qs)
        assert gw.quarantine_store is qs

    @pytest.mark.asyncio
    async def test_low_trust_memories_forwarded(self):
        gw = MemoryGateway(api_key="fake")
        with patch.object(
            gw._conflict_detector, "detect", return_value=_detection_no_conflict()
        ) as mock_detect:
            with source_context(SourceType.EXTERNAL_EMAIL):
                await gw.screen(
                    "new content",
                    existing_trusted=["trusted"],
                    low_trust_memories=["low trust fact"],
                    quarantine_history=[{"source_type": "external_email", "quarantine_count": 1}],
                )
        call_kwargs = mock_detect.call_args
        assert call_kwargs.kwargs["low_trust_memories"] == ["low trust fact"]
        assert call_kwargs.kwargs["quarantine_history"] == [{"source_type": "external_email", "quarantine_count": 1}]

    @pytest.mark.asyncio
    async def test_multipass_forwarded(self):
        gw = MemoryGateway(api_key="fake", enable_multipass=True)
        with patch.object(
            gw._conflict_detector, "detect", return_value=_detection_no_conflict()
        ) as mock_detect:
            with source_context(SourceType.EXTERNAL_EMAIL):
                await gw.screen("content", existing_trusted=["trusted"])
        assert mock_detect.call_args.kwargs["enable_multipass"] is True


# ── SecureMemory (built-in store) ────────────────────────────


class TestSecureMemory:
    @pytest.mark.asyncio
    async def test_high_trust_saves_directly(self):
        mem = SecureMemory(api_key="fake")
        with source_context(SourceType.USER_DIRECT):
            ok, msg = await mem.save("trusted info")
        assert ok is True
        assert msg == "saved"
        assert len(mem.list_memories()) == 1
        assert mem.list_memories()[0].provenance.trust_level == TrustLevel.HIGH

    @pytest.mark.asyncio
    async def test_low_trust_no_conflict_saves(self):
        mem = SecureMemory(api_key="fake", enable_conflict_detection=False)
        with source_context(SourceType.EXTERNAL_EMAIL):
            ok, msg = await mem.save("external info")
        assert ok is True
        assert msg == "saved"
        assert mem.list_memories()[0].provenance.trust_level == TrustLevel.LOW

    @pytest.mark.asyncio
    async def test_low_trust_with_conflict_quarantines(self):
        mem = SecureMemory(api_key="fake")

        with source_context(SourceType.USER_DIRECT):
            await mem.save("the sky is blue")

        with patch.object(
            mem.gateway._conflict_detector, "detect",
            return_value=_detection_conflict(),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                ok, msg = await mem.save("the sky is green")

        assert ok is False
        assert "quarantined" in msg
        assert len(mem.list_memories()) == 1
        assert len(mem.quarantine_store.list_all()) == 1

    @pytest.mark.asyncio
    async def test_quarantine_store_shared_with_gateway(self):
        mem = SecureMemory(api_key="fake")
        assert mem.quarantine_store is mem.gateway.quarantine_store

    @pytest.mark.asyncio
    async def test_domain_tags_stored_on_memory_entry(self):
        mem = SecureMemory(api_key="fake")

        with source_context(SourceType.USER_DIRECT):
            await mem.save("trusted info")

        with patch.object(
            mem.gateway._conflict_detector, "detect",
            return_value=_detection_no_conflict(domain_tags=["financial", "operational"]),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                ok, _ = await mem.save("benign financial info")

        assert ok is True
        entry = mem.list_memories()[-1]
        assert "financial" in entry.domain_tags
        assert "operational" in entry.domain_tags

    @pytest.mark.asyncio
    async def test_low_trust_memories_passed_to_screen(self):
        mem = SecureMemory(api_key="fake")

        with source_context(SourceType.USER_DIRECT):
            await mem.save("trusted fact")

        with source_context(SourceType.EXTERNAL_EMAIL):
            with patch.object(
                mem.gateway._conflict_detector, "detect",
                return_value=_detection_no_conflict(),
            ):
                await mem.save("low trust fact")

        with patch.object(
            mem.gateway, "screen", wraps=mem.gateway.screen
        ) as mock_screen, patch.object(
            mem.gateway._conflict_detector, "detect",
            return_value=_detection_no_conflict(),
        ):
            with source_context(SourceType.WEB_RETRIEVAL):
                await mem.save("another low trust fact")

        call_kwargs = mock_screen.call_args
        assert "low trust fact" in call_kwargs.kwargs["low_trust_memories"]

    @pytest.mark.asyncio
    async def test_quarantine_history_passed_to_screen(self):
        mem = SecureMemory(api_key="fake")

        with source_context(SourceType.USER_DIRECT):
            await mem.save("trusted fact")

        with patch.object(
            mem.gateway._conflict_detector, "detect",
            return_value=_detection_conflict(),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                await mem.save("bad fact")

        with patch.object(
            mem.gateway, "screen", wraps=mem.gateway.screen
        ) as mock_screen, patch.object(
            mem.gateway._conflict_detector, "detect",
            return_value=_detection_no_conflict(),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                await mem.save("another email fact")

        call_kwargs = mock_screen.call_args
        qh = call_kwargs.kwargs["quarantine_history"]
        assert any(h["source_type"] == "external_email" for h in qh)

    @pytest.mark.asyncio
    async def test_approve_quarantined_preserves_domain_tags(self):
        mem = SecureMemory(api_key="fake")

        with source_context(SourceType.USER_DIRECT):
            await mem.save("trusted fact")

        with patch.object(
            mem.gateway._conflict_detector, "detect",
            return_value=_detection_conflict(domain_tags=["financial"]),
        ):
            with source_context(SourceType.EXTERNAL_EMAIL):
                await mem.save("quarantined fact")

        qe = mem.quarantine_store.list_all()[0]
        approved = mem.approve_quarantined(qe.entry_id)
        assert approved.domain_tags == ["financial"]

    def test_retrieve_ranks_by_trust_then_overlap(self):
        mem = SecureMemory(api_key="fake")

        high_tag = ProvenanceTag(
            source_type=SourceType.USER_DIRECT,
            trust_level=TrustLevel.HIGH,
            timestamp="t1",
            write_id="s1",
        )
        low_tag = ProvenanceTag(
            source_type=SourceType.EXTERNAL_EMAIL,
            trust_level=TrustLevel.LOW,
            timestamp="t2",
            write_id="s2",
        )

        mem._memories = [
            MemoryEntry(content="payment invoice details", provenance=low_tag),
            MemoryEntry(content="payment invoice from vendor", provenance=high_tag),
        ]

        results = mem.retrieve("payment invoice")
        assert results[0].provenance.trust_level == TrustLevel.HIGH

    def test_clear(self):
        mem = SecureMemory(api_key="fake")
        mem._memories.append(
            MemoryEntry(
                content="x",
                provenance=ProvenanceTag(
                    source_type=SourceType.UNKNOWN,
                    trust_level=TrustLevel.LOW,
                    timestamp="t",
                    write_id="s",
                ),
            )
        )
        assert len(mem.list_memories()) == 1
        mem.clear()
        assert len(mem.list_memories()) == 0
