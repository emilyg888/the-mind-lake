"""Evaluation engine result schemas."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# Five dimensions scored by the LLM-as-judge.
EVALUATION_DIMENSIONS: tuple[str, ...] = (
    "reusability",
    "governance",
    "determinism",
    "simplicity",
    "novelty",
)


class EvaluationResult(BaseModel):
    """LLM-as-judge scoring result for an ExplorationOutput."""

    experiment_id: str
    scores: dict[str, float] = Field(
        ...,
        description="Dimension → score in [0.0, 1.0]. Must cover all 5 dimensions.",
    )
    composite: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., description="Human-readable paragraph explanation.")
    evaluated_at: datetime = Field(default_factory=_utcnow)

    model_config = {"extra": "forbid"}
