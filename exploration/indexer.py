"""PatternIndexer — builds and maintains the pattern vector index.

Storage format: gzip-compressed JSON at ``patterns/index.json.gz``
(the FR specifies JSON, not binary; gzipping keeps the file small
while remaining human-inspectable with ``gunzip``).
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Callable

from patterns import PatternRegistry
from schemas import IndexEntry, Pattern, VectorIndex

logger = logging.getLogger(__name__)

# Default on-disk index location.
DEFAULT_INDEX_PATH = Path(__file__).resolve().parent.parent / "patterns" / "index.json.gz"


EmbedFn = Callable[[str], list[float]]


class PatternIndexer:
    """Embeds patterns and manages the on-disk vector index.

    ``embed_fn`` is injected — never hardcoded. In production this will
    typically be ``llm_client.embed``; in tests it is a deterministic
    mock returning unit vectors.
    """

    def __init__(
        self,
        registry: PatternRegistry,
        embed_fn: EmbedFn,
        embed_model: str = "custom",
    ) -> None:
        self.registry = registry
        self.embed_fn = embed_fn
        self.embed_model = embed_model

    # ── public API ─────────────────────────────────────────────────────
    def build_index(self) -> VectorIndex:
        """Build a fresh index over every pattern in the registry."""
        entries: list[IndexEntry] = []
        for pattern in self.registry.load():
            entries.append(self._embed_pattern(pattern))
        logger.info("Built vector index with %d entries.", len(entries))
        return VectorIndex(entries=entries, embed_model=self.embed_model)

    def update_index(self, index: VectorIndex, pattern: Pattern) -> VectorIndex:
        """Insert or replace a single entry in ``index`` for ``pattern``.

        Returns a new VectorIndex — callers should persist it via
        :meth:`save_index`.
        """
        new_entry = self._embed_pattern(pattern)
        existing = [e for e in index.entries if e.pattern_id != pattern.id]
        existing.append(new_entry)
        return VectorIndex(
            entries=existing,
            embed_model=index.embed_model,
            built_at=index.built_at,
        )

    def save_index(
        self,
        index: VectorIndex,
        path: str | Path = DEFAULT_INDEX_PATH,
    ) -> Path:
        """Persist the index as gzip-compressed JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = index.model_dump(mode="json")
        with gzip.open(p, "wt", encoding="utf-8") as f:
            json.dump(payload, f)
        logger.info("Saved index → %s (%d entries)", p, len(index.entries))
        return p

    def load_index(
        self,
        path: str | Path = DEFAULT_INDEX_PATH,
    ) -> VectorIndex:
        """Load a previously-saved index from disk."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Index file not found: {p}")
        with gzip.open(p, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return VectorIndex(**payload)

    # ── helpers ────────────────────────────────────────────────────────
    def _embed_pattern(self, pattern: Pattern) -> IndexEntry:
        text = self._pattern_text(pattern)
        vector = self.embed_fn(text)
        if not vector:
            raise ValueError(
                f"embed_fn returned empty vector for pattern '{pattern.id}'"
            )
        return IndexEntry(
            pattern_id=pattern.id,
            tier=pattern.tier,
            tags=list(pattern.tags),
            domain=pattern.domain,
            composite_score=pattern.composite_score,
            confidence=pattern.confidence,
            vector=vector,
        )

    @staticmethod
    def _pattern_text(pattern: Pattern) -> str:
        """Canonical text representation fed to the embedder.

        Mirrors the spec: ``"{title}. {content}. Tags: {tags}. Domain: {domain}. Tier: {tier}."``
        """
        tags_str = ", ".join(pattern.tags) if pattern.tags else "(none)"
        return (
            f"{pattern.title}. {pattern.content}. "
            f"Tags: {tags_str}. Domain: {pattern.domain}. Tier: {pattern.tier}."
        )
