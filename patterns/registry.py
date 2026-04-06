"""Pattern Registry — persistent store for certified patterns.

Storage: flat JSON file (`patterns/registry.json`). File locking prevents
concurrent writes from corrupting the store.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from schemas import Pattern, PatternTier

# Default registry file — override via constructor for tests.
DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "registry.json"


class DuplicatePatternError(ValueError):
    """Raised when an attempt is made to save a pattern with an existing ID."""


class PatternRegistry:
    """Flat-file registry of Gold and Silver patterns.

    The registry is append-and-update: `save(pattern)` inserts a new
    pattern or updates an existing one (same id). Writes are atomic
    (write-temp-then-rename) and guarded by a POSIX file lock.
    """

    def __init__(self, path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write_raw([])

    # ── file I/O ────────────────────────────────────────────────────────
    def _read_raw(self) -> list[dict]:
        with self.path.open("r") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(
                f"registry.json must contain a JSON array, got {type(data).__name__}"
            )
        return data

    def _write_raw(self, data: list[dict]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w") as f:
            json.dump(data, f, indent=2, default=str)
        os.replace(tmp, self.path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """POSIX advisory lock on the registry file during writes."""
        # fcntl is POSIX-only; on Windows this is a no-op fallback.
        try:
            import fcntl  # type: ignore[import-not-found]
        except ImportError:
            yield
            return

        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    # ── public API ──────────────────────────────────────────────────────
    def load(self) -> list[Pattern]:
        """Load all patterns from disk into validated Pattern models."""
        return [Pattern(**row) for row in self._read_raw()]

    def save(self, pattern: Pattern) -> None:
        """Insert or update a pattern. Duplicate IDs are rejected."""
        with self._locked():
            rows = self._read_raw()
            existing_ids = {row["id"] for row in rows}
            if pattern.id in existing_ids:
                raise DuplicatePatternError(
                    f"Pattern id '{pattern.id}' already exists in registry. "
                    "Use update() to modify it."
                )
            rows.append(pattern.model_dump(mode="json"))
            self._write_raw(rows)

    def update(self, pattern: Pattern) -> None:
        """Replace an existing pattern with the same id, touching updated_at."""
        with self._locked():
            rows = self._read_raw()
            found = False
            for i, row in enumerate(rows):
                if row["id"] == pattern.id:
                    updated = pattern.model_copy(
                        update={"updated_at": datetime.now(timezone.utc)}
                    )
                    rows[i] = updated.model_dump(mode="json")
                    found = True
                    break
            if not found:
                raise KeyError(f"Pattern id '{pattern.id}' not found in registry.")
            self._write_raw(rows)

    def get_by_id(self, id: str) -> Pattern | None:
        for pattern in self.load():
            if pattern.id == id:
                return pattern
        return None

    def get_by_tier(self, tier: PatternTier) -> list[Pattern]:
        return [p for p in self.load() if p.tier == tier]

    def search(self, tags: list[str]) -> list[Pattern]:
        """Return patterns matching ANY of the supplied tags."""
        wanted = set(tags)
        return [p for p in self.load() if wanted.intersection(set(p.tags))]

    # ── FR-009 lineage & confidence ────────────────────────────────────
    def update_confidence(self, id: str, new_score: float, alpha: float = 0.3) -> Pattern:
        """Update a pattern's confidence using an exponential moving average.

        confidence_new = alpha * new_score + (1 - alpha) * confidence_old
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        pattern = self.get_by_id(id)
        if pattern is None:
            raise KeyError(f"Pattern id '{id}' not found in registry.")

        new_history = [*pattern.score_history, new_score]
        new_confidence = alpha * new_score + (1 - alpha) * pattern.confidence
        updated = pattern.model_copy(
            update={
                "score_history": new_history,
                "confidence": round(new_confidence, 6),
                "evaluation_count": pattern.evaluation_count + 1,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self.update(updated)
        return updated

    def get_lineage_tree(self, id: str) -> dict:
        """Return the full ancestor tree for a pattern as nested dicts.

        Handles cycles gracefully — logs a warning and stops traversal.
        """
        visited: set[str] = set()
        return self._walk_lineage(id, visited)

    def _walk_lineage(self, id: str, visited: set[str]) -> dict:
        if id in visited:
            import logging

            logging.getLogger(__name__).warning(
                "Lineage cycle detected at pattern '%s' — stopping traversal.", id
            )
            return {"id": id, "cycle": True, "parents": []}
        visited.add(id)

        pattern = self.get_by_id(id)
        if pattern is None:
            return {"id": id, "missing": True, "parents": []}

        return {
            "id": pattern.id,
            "title": pattern.title,
            "tier": pattern.tier,
            "parents": [self._walk_lineage(pid, visited) for pid in pattern.lineage],
        }
