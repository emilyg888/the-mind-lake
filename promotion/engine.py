"""PromotionEngine — deterministic tiering rules.

No LLM involved. Thresholds are enforced strictly and are the single
source of truth for what counts as Gold, Silver, or Rejected.
"""

from __future__ import annotations

import logging

from schemas import EvaluationResult, PromotionDecision

logger = logging.getLogger(__name__)


class PromotionEngine:
    """Applies fixed tier rules from the blueprint.

    Thresholds:
        composite >= 0.85            → gold
        0.60 <= composite < 0.85     → silver
        composite < 0.60             → rejected
    """

    GOLD_THRESHOLD: float = 0.85
    SILVER_THRESHOLD: float = 0.60

    def promote(self, result: EvaluationResult) -> PromotionDecision:
        score = result.composite

        if score >= self.GOLD_THRESHOLD:
            tier = "gold"
            reason = (
                f"Composite {score:.3f} >= GOLD_THRESHOLD ({self.GOLD_THRESHOLD}). "
                f"Promoted to gold tier."
            )
        elif score >= self.SILVER_THRESHOLD:
            tier = "silver"
            reason = (
                f"Composite {score:.3f} below GOLD_THRESHOLD ({self.GOLD_THRESHOLD}) "
                f"but >= SILVER_THRESHOLD ({self.SILVER_THRESHOLD}). "
                f"Promoted to silver tier."
            )
        else:
            tier = "rejected"
            reason = (
                f"Composite {score:.3f} below SILVER_THRESHOLD "
                f"({self.SILVER_THRESHOLD}). Rejected — not written to registry."
            )
            logger.info(
                "Pattern rejected: experiment_id=%s composite=%.3f",
                result.experiment_id,
                score,
            )

        return PromotionDecision(
            experiment_id=result.experiment_id,
            tier=tier,
            composite_score=score,
            reason=reason,
        )
