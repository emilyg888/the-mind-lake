"""Experiment schema — declarative YAML entry-point to the pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Experiment(BaseModel):
    """A declarative, reproducible experiment definition.

    Loaded from YAML at `experiments/*.yaml`. Each experiment describes a
    single run of the pipeline: the task, the mode, the context patterns
    to load, and any constraints to enforce.
    """

    id: str = Field(..., description="Unique slug, e.g. 'local-ai-pipeline-v1'")
    title: str
    description: str
    mode: Literal["exploration", "execution"]
    context_patterns: list[str] = Field(
        default_factory=list,
        description="Pattern IDs loaded from the registry as context.",
    )
    prompt: str = Field(..., description="The task / question for the LLM.")
    constraints: list[str] = Field(
        default_factory=list,
        description="Hard rules, e.g. 'no SQL in LLM', 'governed only'.",
    )
    max_alternatives: int = 5
    created_at: datetime = Field(default_factory=_utcnow)

    model_config = {
        "extra": "forbid",  # reject unknown keys — catches typos in YAML
    }
