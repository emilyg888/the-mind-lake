"""EvaluationEngine — LLM-as-judge scoring across 5 dimensions.

Rubric dimensions:
    reusability, governance, determinism, simplicity, novelty

Each is scored in [0.0, 1.0]. The composite is a (configurable) weighted
average, default equal weights.
"""

from __future__ import annotations

import json
import logging

from llm import LLMClient
from schemas import EvaluationResult, ExplorationOutput, Pattern
from schemas.evaluation import EVALUATION_DIMENSIONS

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS: dict[str, float] = {
    dim: 1.0 / len(EVALUATION_DIMENSIONS) for dim in EVALUATION_DIMENSIONS
}


EVALUATION_SYSTEM_PROMPT = """\
You are the EVALUATION engine of The Mind Lake.

Your job is to score a candidate exploration output across FIVE dimensions
using the rubric below. You are a judge, not a generator.

RUBRIC — score each dimension in the range [0.0, 1.0]:

- reusability : Can this pattern be applied in other contexts?
- governance  : Does it respect constraints (no SQL in LLM, external PEP)?
- determinism : Would it produce consistent outputs if re-run?
- simplicity  : Is it as simple as possible without being simplistic?
- novelty     : Does it introduce a genuinely new approach?

Return a JSON object with this exact shape — no commentary:

{
  "scores": {
    "reusability": <float>,
    "governance":  <float>,
    "determinism": <float>,
    "simplicity":  <float>,
    "novelty":     <float>
  },
  "rationale": "<one human-readable paragraph explaining the scores>"
}
"""


class EvaluationEngine:
    """Scores an ExplorationOutput using an LLM-as-judge approach.

    Weights are configurable via the constructor so tests and experiments
    can bias evaluation toward (e.g.) governance or novelty.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.llm = llm_client
        self.weights = self._validate_weights(weights or DEFAULT_WEIGHTS)

    # ── main entries ──────────────────────────────────────────────────
    def evaluate(self, output: ExplorationOutput) -> EvaluationResult:
        """Score an ExplorationOutput — the primary pipeline entry point."""
        user_prompt = self._build_user_prompt_for_output(output)
        return self._score(experiment_id=output.experiment_id, user_prompt=user_prompt)

    def evaluate_pattern(self, pattern: Pattern) -> EvaluationResult:
        """Score an existing Pattern — used by the regression test suite.

        Uses the same rubric but the "thing being evaluated" is the pattern
        content rather than a freshly generated exploration output.
        """
        user_prompt = (
            f"Pattern id: {pattern.id}\n"
            f"Title: {pattern.title}\n"
            f"Tier: {pattern.tier}\n"
            f"Domain: {pattern.domain}\n"
            f"Tags: {', '.join(pattern.tags)}\n\n"
            f"Content:\n{pattern.content}\n"
        )
        return self._score(experiment_id=pattern.id, user_prompt=user_prompt)

    # ── scoring core ──────────────────────────────────────────────────
    def _score(self, experiment_id: str, user_prompt: str) -> EvaluationResult:
        response = self.llm.complete(
            system=EVALUATION_SYSTEM_PROMPT, user=user_prompt
        )
        scores, rationale = self._parse_response(response.text)
        clamped = self._clamp_scores(scores)
        composite = self._composite(clamped)

        return EvaluationResult(
            experiment_id=experiment_id,
            scores=clamped,
            composite=composite,
            rationale=rationale,
        )

    # ── helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _validate_weights(weights: dict[str, float]) -> dict[str, float]:
        missing = set(EVALUATION_DIMENSIONS) - set(weights.keys())
        if missing:
            raise ValueError(f"Missing evaluation weights for dimensions: {missing}")
        extra = set(weights.keys()) - set(EVALUATION_DIMENSIONS)
        if extra:
            raise ValueError(f"Unknown evaluation dimensions: {extra}")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("Evaluation weights must sum to a positive value.")
        return weights

    @staticmethod
    def _parse_response(text: str) -> tuple[dict[str, float], str]:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            if stripped.lower().startswith("json"):
                stripped = stripped[4:].lstrip()
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Evaluation response was not valid JSON: {e}\n"
                f"--- raw response ---\n{text[:400]}"
            ) from e

        scores = data.get("scores")
        if not isinstance(scores, dict):
            raise ValueError("Evaluation response missing 'scores' dict.")

        rationale = data.get("rationale", "")
        if not isinstance(rationale, str) or not rationale.strip():
            rationale = "(no rationale provided)"

        # Coerce numeric strings if the LLM returned them.
        coerced: dict[str, float] = {}
        for dim in EVALUATION_DIMENSIONS:
            val = scores.get(dim)
            if val is None:
                raise ValueError(f"Evaluation response missing score for '{dim}'.")
            try:
                coerced[dim] = float(val)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Score for '{dim}' is not numeric: {val!r}"
                ) from e
        return coerced, rationale

    @staticmethod
    def _clamp_scores(scores: dict[str, float]) -> dict[str, float]:
        clamped: dict[str, float] = {}
        for dim, val in scores.items():
            if val < 0.0 or val > 1.0:
                logger.warning(
                    "Evaluation score for '%s' out of range (%.3f) — clamping.",
                    dim,
                    val,
                )
            clamped[dim] = max(0.0, min(1.0, val))
        return clamped

    def _composite(self, scores: dict[str, float]) -> float:
        total_weight = sum(self.weights.values())
        weighted = sum(self.weights[dim] * scores[dim] for dim in EVALUATION_DIMENSIONS)
        return round(weighted / total_weight, 6)

    @staticmethod
    def _build_user_prompt_for_output(output: ExplorationOutput) -> str:
        lines = [
            f"Experiment id: {output.experiment_id}",
            f"Mode: {output.mode}",
            f"Alternatives ({len(output.alternatives)}):",
            "",
        ]
        for i, alt in enumerate(output.alternatives, 1):
            lines.append(f"{i}. {alt.title}")
            lines.append(f"   {alt.description}")
            if alt.trade_offs:
                for t in alt.trade_offs:
                    lines.append(f"   - {t}")
            lines.append("")
        return "\n".join(lines)
