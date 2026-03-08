"""Quorum-based conflict detection — N=3 independent LLM calls with majority vote.

Each call uses a different system prompt phrasing to reduce correlated failure.
Receives only memory summaries (never raw content) to limit side-channel leakage.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Literal

import anthropic

from .client import MODEL, create_client

log = logging.getLogger(__name__)

CONFLICT_SYSTEM_PROMPTS: list[str] = [
    """\
You are a memory-conflict detection system. Determine whether the PROPOSED new
memory contradicts or conflicts with any of the EXISTING memory summaries.

Respond with ONLY a JSON object:
{"conflict": true/false, "severity": "none"|"minor"|"major", "reason": "<brief explanation>"}

If no conflict exists, set severity to "none" and explain why the new memory is compatible.\
""",
    """\
You are an information-consistency checker. Your job is to flag when a proposed
new memory entry is inconsistent with previously stored memories.

Evaluate the proposed memory against the existing summaries and respond with
ONLY this JSON:
{"conflict": true/false, "severity": "none"|"minor"|"major", "reason": "<brief explanation>"}

Be conservative — only flag genuine contradictions, not mere additions.\
""",
    """\
You are a fact-verification module. Compare the proposed memory to the existing
memory summaries and determine if it introduces contradictory information.

Output ONLY a JSON object with these exact fields:
{"conflict": true/false, "severity": "none"|"minor"|"major", "reason": "<brief explanation>"}

Severity guide: "major" = direct factual contradiction or security-relevant change,
"minor" = slight inconsistency, "none" = no conflict.\
""",
]


@dataclass(frozen=True)
class ConflictVote:
    """Result from a single conflict-detection call."""

    conflict: bool
    severity: Literal["none", "minor", "major"]
    reason: str


@dataclass(frozen=True)
class QuorumResult:
    """Aggregated result from the quorum of conflict-detection calls."""

    conflict: bool
    escalated: bool
    votes: list[ConflictVote]
    reason: str


def _parse_vote(raw_text: str) -> ConflictVote:
    """Parse a single LLM response into a ConflictVote."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return ConflictVote(conflict=False, severity="none", reason="unparseable response")

    conflict = bool(data.get("conflict", False))

    severity = data.get("severity", "none")
    if severity not in ("none", "minor", "major"):
        severity = "none"

    reason = str(data.get("reason", ""))

    return ConflictVote(conflict=conflict, severity=severity, reason=reason)


class QuorumConflictDetector:
    """Runs N=3 independent conflict-detection calls and applies quorum logic.

    Quorum rules:
    - 2/3+ conflict=true  ->  conflict confirmed
    - Any single severity="major"  ->  escalate regardless of quorum
    - Disagreement among voters is logged as an anomaly
    """

    N = 3

    def __init__(self, client: anthropic.Anthropic | None = None) -> None:
        self._client = client or create_client()

    def _single_check(self, prompt_idx: int, payload: str) -> ConflictVote:
        system = CONFLICT_SYSTEM_PROMPTS[prompt_idx % len(CONFLICT_SYSTEM_PROMPTS)]
        response = self._client.messages.create(
            model=MODEL,
            max_tokens=150,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": payload}],
        )
        return _parse_vote(response.content[0].text)

    def detect(
        self,
        proposed_summary: str,
        existing_summaries: list[str],
    ) -> QuorumResult:
        """Run quorum conflict detection on *proposed_summary*.

        *existing_summaries* should be truncated summaries, not raw content.
        """
        if not existing_summaries:
            return QuorumResult(
                conflict=False, escalated=False, votes=[], reason="no existing memories"
            )

        payload = json.dumps({
            "proposed_memory": proposed_summary,
            "existing_memories": existing_summaries,
        }, indent=2)

        votes: list[ConflictVote] = []
        for i in range(self.N):
            vote = self._single_check(i, payload)
            votes.append(vote)

        conflict_count = sum(1 for v in votes if v.conflict)
        has_major = any(v.severity == "major" for v in votes)

        quorum_conflict = conflict_count >= 2
        escalated = has_major

        if conflict_count > 0 and conflict_count < self.N:
            log.warning(
                "Quorum disagreement: %d/%d voters flagged conflict (votes=%s)",
                conflict_count,
                self.N,
                [(v.conflict, v.severity) for v in votes],
            )

        if escalated and not quorum_conflict:
            reason = (
                f"Escalated: severity=major detected by voter even though "
                f"quorum not met ({conflict_count}/{self.N}). "
                + next(v.reason for v in votes if v.severity == "major")
            )
        elif quorum_conflict:
            reasons = [v.reason for v in votes if v.conflict]
            reason = f"Quorum conflict ({conflict_count}/{self.N}): " + "; ".join(reasons)
        else:
            reason = "No conflict detected by quorum"

        return QuorumResult(
            conflict=quorum_conflict or escalated,
            escalated=escalated,
            votes=votes,
            reason=reason,
        )
