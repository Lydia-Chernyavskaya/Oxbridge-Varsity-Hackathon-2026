"""Anthropic client setup — single model constant, minimal client factory."""

from __future__ import annotations

import anthropic

MODEL: str = "claude-haiku-4-5-20251001"


def create_client() -> anthropic.Anthropic:
    """Return an Anthropic client that reads ANTHROPIC_API_KEY from the env."""
    return anthropic.Anthropic()
