"""Pattern schema — a certified unit of reusable intelligence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


PatternTier = Literal["gold", "silver"]


class Pattern(BaseModel):
    """A reusable pattern stored in the registry.

    Patterns start as experimental ideas, get evaluated, and are promoted
    into Gold or Silver tiers. Lineage and confidence fields (FR-009)
    track how a pattern evolves and how trusted it is over time.
    """

    id: str
    title: str
    tier: PatternTier
    tags: list[str] = Field(default_factory=list)
    domain: str
    composite_score: float = Field(..., ge=0.0, le=1.0)
    content: str

    # FR-009 — lineage & confidence tracking
    lineage: list[str] = Field(
        default_factory=list,
        description="IDs of parent patterns this evolved from.",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Exponential moving average of composite scores.",
    )
    evaluation_count: int = Field(default=1, ge=1)
    score_history: list[float] = Field(
        default_factory=list,
        description="All composite scores seen for this pattern.",
    )

    version: int = 1
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    model_config = {"extra": "forbid"}
