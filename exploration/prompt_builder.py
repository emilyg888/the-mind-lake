"""PromptBuilder — constructs mode-aware system prompts from brain.md rules.

The system prompt is not static: it is assembled from an identity block,
a mode declaration, the active mode's behaviour rules, the loaded context
patterns, and any experiment constraints.
"""

from __future__ import annotations

from typing import Literal

from schemas import Pattern


# ── Identity ───────────────────────────────────────────────────────────────
IDENTITY_BLOCK = """\
You are operating within The Mind Lake — a self-improving pattern system.

- Repo is the source of truth.
- The LLM is a reasoning engine, not a database and not an executor.
- Patterns are more important than prompts.
- Knowledge compounds over time.
"""

# ── Mode-specific rules ────────────────────────────────────────────────────
EXPLORATION_RULES = """\
You are in EXPLORATION MODE.

Behaviour rules:
- Use context as inspiration, not constraints.
- Generate alternatives and new ideas.
- Combine patterns creatively across domains.
- Surface trade-offs explicitly for every alternative.
- Challenge assumptions where useful.
"""

EXECUTION_RULES = """\
You are in EXECUTION MODE.

Behaviour rules:
- Use only certified (Gold) patterns.
- Use only certified patterns. Ensure determinism.
- Be deterministic, governed, and structured.
- Enforce all constraints as hard rules.
- Do not speculate or introduce unreferenced approaches.
"""

# ── Output format instructions ─────────────────────────────────────────────
EXPLORATION_OUTPUT_FORMAT = """\
OUTPUT FORMAT

Return a JSON object with this exact shape:

{{
  "alternatives": [
    {{
      "title": "...",
      "description": "...",
      "trade_offs": ["...", "..."]
    }}
    // up to {max_alternatives} alternatives
  ]
}}

Return only the JSON object — no surrounding commentary.
"""

EXECUTION_OUTPUT_FORMAT = """\
OUTPUT FORMAT

Return a JSON object with this exact shape:

{{
  "alternatives": [
    {{
      "title": "Recommended Approach",
      "description": "...",
      "trade_offs": ["...", "..."]
    }}
  ]
}}

Return exactly one entry representing the single recommended approach
justified by the certified patterns.
"""


class PromptBuilder:
    """Builds mode-aware system prompts for the Exploration Engine.

    The same builder is used for both modes — only the assembled content
    differs. This guarantees the only thing that changes between modes is
    what the spec says should change.
    """

    def build_system_prompt(
        self,
        mode: Literal["exploration", "execution"],
        context_patterns: list[Pattern],
        constraints: list[str],
        max_alternatives: int = 5,
        context_content_override: str | None = None,
    ) -> str:
        """Assemble the system prompt for the given mode.

        If ``context_content_override`` is provided, it replaces the
        formatted pattern block entirely. This is how the RAG pipeline
        injects a pre-built, budget-capped context block from the
        :class:`~exploration.context_injector.ConfidenceWeightedInjector`.
        """
        if mode == "exploration":
            rules = EXPLORATION_RULES
            output_format = EXPLORATION_OUTPUT_FORMAT.format(
                max_alternatives=max_alternatives
            )
        elif mode == "execution":
            rules = EXECUTION_RULES
            output_format = EXECUTION_OUTPUT_FORMAT
        else:  # pragma: no cover — type system prevents this
            raise ValueError(f"Unknown mode: {mode!r}")

        if context_content_override is not None:
            context_block = context_content_override
            if not context_block.endswith("\n"):
                context_block += "\n"
        else:
            context_block = self._format_patterns(context_patterns)

        sections = [
            "=== IDENTITY ===",
            IDENTITY_BLOCK,
            "=== MODE ===",
            rules,
            "=== CONTEXT PATTERNS ===",
            context_block,
            "=== CONSTRAINTS ===",
            self._format_constraints(constraints),
            "=== OUTPUT FORMAT ===",
            output_format,
        ]
        return "\n".join(sections).strip() + "\n"

    # ── section formatters ─────────────────────────────────────────────
    @staticmethod
    def _format_patterns(patterns: list[Pattern]) -> str:
        if not patterns:
            return "(no context patterns loaded)\n"
        lines = []
        for p in patterns:
            lines.append(f"### [{p.tier.upper()}] {p.title} ({p.id})")
            lines.append(f"Domain: {p.domain}")
            if p.tags:
                lines.append(f"Tags: {', '.join(p.tags)}")
            lines.append(p.content)
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _format_constraints(constraints: list[str]) -> str:
        if not constraints:
            return "(none)\n"
        return "\n".join(f"- {c}" for c in constraints) + "\n"
