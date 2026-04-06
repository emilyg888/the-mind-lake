"""Promotion decision schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


PromotionTier = Literal["gold", "silver", "rejected"]


class PromotionDecision(BaseModel):
    """Deterministic tier assignment produced by the Promotion Engine."""

    experiment_id: str
    tier: PromotionTier
    composite_score: float = Field(..., ge=0.0, le=1.0)
    reason: str
    decided_at: datetime = Field(default_factory=_utcnow)

    model_config = {"extra": "forbid"}
