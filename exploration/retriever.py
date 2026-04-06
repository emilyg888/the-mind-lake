"""SemanticRetriever — hybrid vector search with an external PEP.

The retriever is split into two collaborating classes:

- ``PolicyEnforcementPoint`` — a separate, auditable filter class that
  decides which candidate patterns are allowed in the current mode.
  Separation is deliberate: governance rules live outside the LLM
  path and must be independently testable.

- ``SemanticRetriever`` — embeds the query, ranks all index entries
  by cosine similarity, hands the ranked list to the PEP, and truncates
  to ``top_k`` AFTER filtering (filter-first, truncate-second).
"""

from __future__ import annotations

import logging
from typing import Callable, Literal

import numpy as np

from patterns import PatternRegistry
from schemas import IndexEntry, Pattern, RetrievedPattern, VectorIndex

logger = logging.getLogger(__name__)

EmbedFn = Callable[[str], list[float]]


# ── external PEP ───────────────────────────────────────────────────────────
class PolicyEnforcementPoint:
    """External governance gate.

    Enforces the Mind Lake tier rules:

    - exploration mode → gold + silver allowed
    - execution mode  → gold only

    This class has ZERO knowledge of the LLM or the retriever. It is a
    pure function over candidates + mode, replaceable and auditable.
    """

    ALLOWED_TIERS_BY_MODE: dict[str, set[str]] = {
        "exploration": {"gold", "silver"},
        "execution": {"gold"},
    }

    def filter(
        self,
        candidates: list[IndexEntry],
        mode: str,
    ) -> list[IndexEntry]:
        allowed = self.ALLOWED_TIERS_BY_MODE.get(mode)
        if allowed is None:
            raise ValueError(
                f"Unknown mode '{mode}'. Expected one of: "
                f"{sorted(self.ALLOWED_TIERS_BY_MODE)}."
            )

        kept: list[IndexEntry] = []
        for entry in candidates:
            if entry.tier in allowed:
                kept.append(entry)
            else:
                logger.info(
                    "PEP blocked pattern '%s' (tier=%s) in mode '%s'.",
                    entry.pattern_id,
                    entry.tier,
                    mode,
                )
        return kept


# ── semantic retriever ─────────────────────────────────────────────────────
class SemanticRetriever:
    """Cosine-similarity retriever over a :class:`VectorIndex`.

    Similarity is computed in pure NumPy to keep the dependency footprint
    minimal (no vector DB). Pattern objects are fetched from the registry
    so callers receive full Pattern models rather than just IDs.
    """

    def __init__(
        self,
        index: VectorIndex,
        embed_fn: EmbedFn,
        pep: PolicyEnforcementPoint,
        registry: PatternRegistry,
    ) -> None:
        self.index = index
        self.embed_fn = embed_fn
        self.pep = pep
        self.registry = registry

        # Pre-stack vectors once at construction for fast cosine scoring.
        if index.entries:
            self._matrix: np.ndarray = np.asarray(
                [e.vector for e in index.entries], dtype=np.float64
            )
            self._row_norms: np.ndarray = np.linalg.norm(self._matrix, axis=1)
        else:
            self._matrix = np.empty((0, 0), dtype=np.float64)
            self._row_norms = np.empty((0,), dtype=np.float64)

    def retrieve(
        self,
        query: str,
        mode: Literal["exploration", "execution"],
        top_k: int = 10,
    ) -> list[RetrievedPattern]:
        """Retrieve top-k patterns for ``query`` under ``mode`` governance."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not self.index.entries:
            return []

        # 1. Embed query and score every index entry by cosine similarity.
        query_vec = np.asarray(self.embed_fn(query), dtype=np.float64)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm == 0.0:
            logger.warning("Query embedding has zero norm — returning no results.")
            return []

        dots = self._matrix @ query_vec
        denom = self._row_norms * q_norm
        # Avoid division by zero for pathological entries.
        similarities = np.where(denom > 0.0, dots / denom, 0.0)

        # 2. Rank all candidates by similarity (descending).
        ranked_indices = np.argsort(-similarities)
        ranked_entries: list[tuple[IndexEntry, float]] = [
            (self.index.entries[int(i)], float(similarities[int(i)]))
            for i in ranked_indices
        ]

        # 3. PEP filter — applied BEFORE top_k truncation.
        allowed_entries = set(
            id(e) for e in self.pep.filter([e for e, _ in ranked_entries], mode)
        )
        filtered: list[tuple[IndexEntry, float]] = [
            (entry, sim)
            for entry, sim in ranked_entries
            if id(entry) in allowed_entries
        ]

        # 4. Take top_k from the PEP-approved list.
        limited = filtered[:top_k]

        # 5. Materialise into RetrievedPattern objects with full Pattern data.
        results: list[RetrievedPattern] = []
        for entry, sim in limited:
            pattern = self.registry.get_by_id(entry.pattern_id)
            if pattern is None:
                logger.warning(
                    "Index entry '%s' has no matching pattern in registry — skipping.",
                    entry.pattern_id,
                )
                continue
            results.append(
                RetrievedPattern(
                    pattern_id=entry.pattern_id,
                    pattern=pattern,
                    similarity=_clamp01(sim),
                    tier=entry.tier,
                    allowed_by_pep=True,
                )
            )
        return results


def _clamp01(x: float) -> float:
    """Clamp a cosine score into [0.0, 1.0] for schema validation.

    Cosine of unit vectors lives in [-1, 1] but for our governance-safe,
    always-positive embeddings it is typically [0, 1]. We clamp defensively.
    """
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x
