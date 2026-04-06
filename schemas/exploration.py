"""Exploration engine output schemas."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Alternative(BaseModel):
    """A single candidate idea / architecture produced by the LLM."""

    title: str
    description: str
    trade_offs: list[str] = Field(default_factory=list)


class ExplorationOutput(BaseModel):
    """Structured output from the Exploration Engine."""

    experiment_id: str
    mode: str
    alternatives: list[Alternative]
    raw_response: str
    generated_at: datetime = Field(default_factory=_utcnow)

    model_config = {"extra": "forbid"}
