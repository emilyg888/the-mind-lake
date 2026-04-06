"""RAG schemas — vector index, retrieved patterns, and context blocks."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from schemas.pattern import Pattern


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── FR-RAG-001 ─────────────────────────────────────────────────────────────
class IndexEntry(BaseModel):
    """One row of the pattern vector index."""

    pattern_id: str
    tier: str
    tags: list[str]
    domain: str
    composite_score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    vector: list[float]

    model_config = {"extra": "forbid"}


class VectorIndex(BaseModel):
    """Persisted pattern embedding index."""

    entries: list[IndexEntry]
    embed_model: str
    built_at: datetime = Field(default_factory=_utcnow)

    model_config = {"extra": "forbid"}


# ── FR-RAG-002 ─────────────────────────────────────────────────────────────
class RetrievedPattern(BaseModel):
    """A pattern returned from the retrieval pipeline."""

    pattern_id: str
    pattern: Pattern
    similarity: float = Field(..., ge=0.0, le=1.0)
    tier: str
    allowed_by_pep: bool

    model_config = {"extra": "forbid"}


# ── FR-RAG-003 ─────────────────────────────────────────────────────────────
class ContextBlock(BaseModel):
    """Rendered, budget-capped context block ready for injection."""

    patterns_injected: list[str] = Field(default_factory=list)
    patterns_truncated: list[str] = Field(default_factory=list)
    total_tokens_estimated: int = 0
    content: str = ""
    built_at: datetime = Field(default_factory=_utcnow)

    model_config = {"extra": "forbid"}
