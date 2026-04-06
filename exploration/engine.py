"""ExplorationEngine — LLM-powered idea generation."""

from __future__ import annotations

import json
import logging

from exploration.prompt_builder import PromptBuilder
from llm import LLMClient
from patterns import PatternRegistry
from schemas import Alternative, Experiment, ExplorationOutput, Pattern

logger = logging.getLogger(__name__)


class ExplorationEngine:
    """Runs the Exploration step of the pipeline.

    Loads context patterns from the registry according to the experiment's
    mode, builds a system prompt via `PromptBuilder`, calls the LLM, and
    returns a structured `ExplorationOutput`.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        pattern_registry: PatternRegistry,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.llm = llm_client
        self.registry = pattern_registry
        self.prompt_builder = prompt_builder or PromptBuilder()

    # ── main entry ─────────────────────────────────────────────────────
    def run(
        self,
        experiment: Experiment,
        context_content_override: str | None = None,
    ) -> ExplorationOutput:
        """Run the exploration step.

        Args:
            experiment: The validated experiment definition.
            context_content_override: A pre-built context block (e.g.
                from :class:`ConfidenceWeightedInjector`). When supplied,
                the engine does NOT consult the registry for context
                patterns — the override is injected verbatim.
        """
        if context_content_override is None:
            context_patterns = self._load_context_patterns(experiment)
        else:
            context_patterns = []

        system_prompt = self.prompt_builder.build_system_prompt(
            mode=experiment.mode,
            context_patterns=context_patterns,
            constraints=experiment.constraints,
            max_alternatives=experiment.max_alternatives,
            context_content_override=context_content_override,
        )
        user_prompt = self._build_user_prompt(experiment)

        logger.debug("ExplorationEngine calling LLM for experiment=%s", experiment.id)
        response = self.llm.complete(system=system_prompt, user=user_prompt)

        alternatives = self._parse_alternatives(response.text)

        return ExplorationOutput(
            experiment_id=experiment.id,
            mode=experiment.mode,
            alternatives=alternatives,
            raw_response=response.text,
        )

    # ── context loading ────────────────────────────────────────────────
    def _load_context_patterns(self, experiment: Experiment) -> list[Pattern]:
        """Exploration → gold + silver. Execution → gold only.

        Within each allowed tier, only the ids listed in
        `experiment.context_patterns` are loaded.
        """
        requested = set(experiment.context_patterns)
        allowed_tiers: set[str]
        if experiment.mode == "exploration":
            allowed_tiers = {"gold", "silver"}
        else:
            allowed_tiers = {"gold"}

        loaded: list[Pattern] = []
        for pid in experiment.context_patterns:
            pattern = self.registry.get_by_id(pid)
            if pattern is None:
                logger.warning(
                    "Context pattern '%s' requested but not in registry — skipping.",
                    pid,
                )
                continue
            if pattern.tier not in allowed_tiers:
                logger.info(
                    "Skipping pattern '%s' (tier=%s) — not allowed in mode '%s'.",
                    pid,
                    pattern.tier,
                    experiment.mode,
                )
                continue
            loaded.append(pattern)

        # Preserve request order but dedupe in case of duplicates.
        seen: set[str] = set()
        deduped: list[Pattern] = []
        for p in loaded:
            if p.id in seen:
                continue
            seen.add(p.id)
            deduped.append(p)
        # Silence unused-var lint.
        _ = requested
        return deduped

    # ── user prompt ────────────────────────────────────────────────────
    @staticmethod
    def _build_user_prompt(experiment: Experiment) -> str:
        return (
            f"Experiment: {experiment.title}\n"
            f"Description: {experiment.description}\n\n"
            f"Task:\n{experiment.prompt}\n\n"
            f"Generate up to {experiment.max_alternatives} alternatives."
        )

    # ── response parsing ───────────────────────────────────────────────
    @staticmethod
    def _parse_alternatives(text: str) -> list[Alternative]:
        """Parse the LLM's JSON response into Alternative models.

        Tolerant of surrounding whitespace and ```json fences. Raises
        ValueError with a clear message if parsing fails.
        """
        stripped = text.strip()
        # Remove common markdown fences
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            # Drop a leading "json\n" hint if present
            if stripped.lower().startswith("json"):
                stripped = stripped[4:].lstrip()

        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Exploration response was not valid JSON: {e}\n"
                f"--- raw response ---\n{text[:400]}"
            ) from e

        raw_alts = data.get("alternatives", [])
        if not isinstance(raw_alts, list):
            raise ValueError(
                f"Expected 'alternatives' to be a list, got {type(raw_alts).__name__}"
            )

        return [Alternative(**alt) for alt in raw_alts]
