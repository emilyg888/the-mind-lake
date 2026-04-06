"""ConfidenceWeightedInjector — token-budgeted context assembly.

Implements the FR-RAG-003 Gold pattern: high-confidence patterns get
their full text injected, lower-confidence patterns get a summary-only
injection, and the whole block is capped to a configurable token budget.
"""

from __future__ import annotations

import logging

from patterns import PatternRegistry
from schemas import ContextBlock, Pattern, RetrievedPattern

logger = logging.getLogger(__name__)

# Approximate token/character ratio — OpenAI/Anthropic both average ~4
# characters per token for English text.
_CHARS_PER_TOKEN = 4


class ConfidenceWeightedInjector:
    """Builds a :class:`ContextBlock` from retrieved patterns.

    Ordering: patterns are sorted by confidence descending so the most
    reliable context appears first in the block. Once the cumulative
    token estimate exceeds ``token_budget``, the remaining patterns are
    truncated and logged at WARNING level.
    """

    def __init__(
        self,
        registry: PatternRegistry,
        token_budget: int = 4000,
        high_confidence_threshold: float = 0.85,
        summary_ratio: float = 0.3,
    ) -> None:
        if token_budget <= 0:
            raise ValueError(f"token_budget must be positive, got {token_budget}")
        if not 0.0 <= high_confidence_threshold <= 1.0:
            raise ValueError(
                "high_confidence_threshold must be in [0, 1], got "
                f"{high_confidence_threshold}"
            )
        if not 0.0 < summary_ratio <= 1.0:
            raise ValueError(
                f"summary_ratio must be in (0, 1], got {summary_ratio}"
            )
        self.registry = registry
        self.token_budget = token_budget
        self.high_confidence_threshold = high_confidence_threshold
        self.summary_ratio = summary_ratio

    # ── main entry ─────────────────────────────────────────────────────
    def build_context(self, retrieved: list[RetrievedPattern]) -> ContextBlock:
        # Sort by confidence descending — the most reliable patterns
        # should appear first in the rendered block.
        ordered = sorted(
            retrieved, key=lambda r: r.pattern.confidence, reverse=True
        )

        injected_ids: list[str] = []
        truncated_ids: list[str] = []
        rendered_sections: list[str] = []
        cumulative_tokens = 0

        for rp in ordered:
            pattern = rp.pattern
            body = self._select_body(pattern)
            section = self._format_section(pattern, body)
            section_tokens = self._estimate_tokens(section)

            if cumulative_tokens + section_tokens > self.token_budget:
                truncated_ids.append(pattern.id)
                continue

            injected_ids.append(pattern.id)
            rendered_sections.append(section)
            cumulative_tokens += section_tokens

        # Anything left over after hitting the budget should be marked
        # truncated too — we logged per-pattern above but also surface
        # the full list via the return value.
        if truncated_ids:
            logger.warning(
                "ConfidenceWeightedInjector: %d pattern(s) truncated by "
                "token budget (%d tokens): %s",
                len(truncated_ids),
                self.token_budget,
                ", ".join(truncated_ids),
            )

        content = "\n".join(rendered_sections) if rendered_sections else (
            "(no context patterns injected)\n"
        )

        return ContextBlock(
            patterns_injected=injected_ids,
            patterns_truncated=truncated_ids,
            total_tokens_estimated=cumulative_tokens,
            content=content,
        )

    # ── helpers ────────────────────────────────────────────────────────
    def _select_body(self, pattern: Pattern) -> str:
        """Full text for high-confidence patterns, summary otherwise."""
        if pattern.confidence >= self.high_confidence_threshold:
            return pattern.content

        # Summary = first N words where N = len(content_words) * summary_ratio.
        words = pattern.content.split()
        keep = max(1, int(len(words) * self.summary_ratio))
        summary = " ".join(words[:keep])
        if keep < len(words):
            summary = summary.rstrip(",.;:") + " …"
        return f"(summary, confidence={pattern.confidence:.2f}) {summary}"

    @staticmethod
    def _format_section(pattern: Pattern, body: str) -> str:
        lines = [
            f"### [{pattern.tier.upper()}] {pattern.title} ({pattern.id})",
            f"Domain: {pattern.domain}",
        ]
        if pattern.tags:
            lines.append(f"Tags: {', '.join(pattern.tags)}")
        lines.append(body)
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Deterministic character-based token estimate.

        We use a fixed characters-per-token ratio (4) so test assertions
        about token budgets are reproducible without a real tokenizer.
        """
        return max(1, len(text) // _CHARS_PER_TOKEN)
