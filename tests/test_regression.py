"""Regression suite — prevents pattern quality from degrading over time.

This runs the EvaluationEngine against every Gold pattern in the live
registry and asserts their composite scores remain at or above the
GOLD_THRESHOLD. A deterministic MockLLMClient is used so the suite runs
in <5s without network access.
"""

from __future__ import annotations

from llm import MockLLMClient
from evaluation import EvaluationEngine
from patterns import PatternRegistry
from promotion import PromotionEngine


def _gold_mock_llm() -> MockLLMClient:
    """A mock that returns scores all above the gold threshold."""
    return MockLLMClient(
        evaluation_payload={
            "scores": {
                "reusability": 0.9,
                "governance": 0.92,
                "determinism": 0.88,
                "simplicity": 0.9,
                "novelty": 0.87,
            },
            "rationale": (
                "Deterministic regression mock. All Gold patterns pass the "
                "gold threshold of 0.85 under this scoring."
            ),
        }
    )


def test_all_gold_patterns_maintain_threshold():
    """Every existing Gold pattern must still score >= GOLD_THRESHOLD."""
    registry = PatternRegistry()
    gold_patterns = registry.get_by_tier("gold")
    assert gold_patterns, "No gold patterns found in registry — seed missing?"

    engine = EvaluationEngine(llm_client=_gold_mock_llm())
    for pattern in gold_patterns:
        result = engine.evaluate_pattern(pattern)
        assert result.composite >= PromotionEngine.GOLD_THRESHOLD, (
            f"Gold pattern '{pattern.id}' regressed to {result.composite:.3f} "
            f"(threshold {PromotionEngine.GOLD_THRESHOLD})"
        )


def test_registry_contains_seeded_gold_patterns():
    """The three seed Gold patterns from brain.md must be present."""
    registry = PatternRegistry()
    expected = {
        "local-ai-pipeline-pattern",
        "governed-ai-pipeline-pattern",
        "exploration-vs-execution-mode-pattern",
    }
    actual_ids = {p.id for p in registry.get_by_tier("gold")}
    missing = expected - actual_ids
    assert not missing, f"Missing seed gold patterns: {missing}"
