"""End-to-end pipeline tests using the MockLLMClient.

These tests exercise every FR together: load YAML → registry → exploration
→ evaluation → promotion → registry update.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import EvaluationEngine
from exploration import ExplorationEngine, PromptBuilder
from llm import MockLLMClient
from orchestrator.experiment_loader import load_experiment
from orchestrator.run_experiment import run_pipeline
from patterns import PatternRegistry
from promotion import PromotionEngine
from schemas import Experiment, Pattern


EXAMPLE_YAML = (
    Path(__file__).resolve().parent.parent / "experiments" / "example_experiment.yaml"
)
LAP_YAML = (
    Path(__file__).resolve().parent.parent
    / "experiments"
    / "local_ai_pipeline_alternatives.yaml"
)


# ── fixtures ───────────────────────────────────────────────────────────────
@pytest.fixture()
def temp_registry(tmp_path: Path) -> PatternRegistry:
    """A PatternRegistry backed by a temp file, seeded with one gold pattern."""
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)
    registry.save(
        Pattern(
            id="seed-pattern",
            title="Seed Pattern",
            tier="gold",
            tags=["seed"],
            domain="test",
            composite_score=0.9,
            content="A seed gold pattern for tests.",
        )
    )
    return registry


@pytest.fixture()
def high_score_llm() -> MockLLMClient:
    """Mock LLM that returns evaluation scores above the gold threshold."""
    return MockLLMClient(
        evaluation_payload={
            "scores": {
                "reusability": 0.9,
                "governance": 0.95,
                "determinism": 0.9,
                "simplicity": 0.85,
                "novelty": 0.85,
            },
            "rationale": "High-quality output across all dimensions.",
        }
    )


@pytest.fixture()
def low_score_llm() -> MockLLMClient:
    return MockLLMClient(
        evaluation_payload={
            "scores": {
                "reusability": 0.4,
                "governance": 0.5,
                "determinism": 0.5,
                "simplicity": 0.4,
                "novelty": 0.3,
            },
            "rationale": "Below the silver threshold — weak across all dimensions.",
        }
    )


# ── FR-001: experiment schema validation ──────────────────────────────────
def test_example_experiment_yaml_is_valid():
    exp = load_experiment(EXAMPLE_YAML)
    assert isinstance(exp, Experiment)
    assert exp.mode in ("exploration", "execution")
    assert exp.id


def test_experiment_schema_validation_rejects_invalid(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: only-id\n")  # missing every other required field
    with pytest.raises(Exception):  # pydantic.ValidationError
        load_experiment(bad)


def test_experiment_schema_rejects_unknown_keys(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "id: x\n"
        "title: t\n"
        "description: d\n"
        "mode: exploration\n"
        "prompt: p\n"
        "unknown_key: foo\n"
    )
    with pytest.raises(Exception):
        load_experiment(bad)


# ── FR-005: registry operations ───────────────────────────────────────────
def test_registry_save_and_get_by_id(temp_registry: PatternRegistry):
    p = temp_registry.get_by_id("seed-pattern")
    assert p is not None
    assert p.tier == "gold"


def test_registry_duplicate_id_raises(temp_registry: PatternRegistry):
    from patterns import DuplicatePatternError

    dup = Pattern(
        id="seed-pattern",
        title="Dup",
        tier="gold",
        tags=[],
        domain="test",
        composite_score=0.9,
        content="dup",
    )
    with pytest.raises(DuplicatePatternError):
        temp_registry.save(dup)


def test_registry_search_by_tag(temp_registry: PatternRegistry):
    results = temp_registry.search(["seed"])
    assert len(results) == 1
    assert temp_registry.search(["nonexistent"]) == []


def test_registry_get_by_tier(temp_registry: PatternRegistry):
    gold = temp_registry.get_by_tier("gold")
    assert all(p.tier == "gold" for p in gold)


# ── FR-009: lineage & confidence ──────────────────────────────────────────
def test_update_confidence_ema(temp_registry: PatternRegistry):
    before = temp_registry.get_by_id("seed-pattern")
    assert before is not None
    updated = temp_registry.update_confidence("seed-pattern", 0.5)
    assert updated.evaluation_count == before.evaluation_count + 1
    assert updated.score_history == [*before.score_history, 0.5]
    # EMA: alpha=0.3 → 0.3*0.5 + 0.7*1.0 = 0.85
    assert abs(updated.confidence - 0.85) < 1e-6


def test_update_confidence_degrades_on_low_scores(temp_registry: PatternRegistry):
    for _ in range(10):
        temp_registry.update_confidence("seed-pattern", 0.3)
    p = temp_registry.get_by_id("seed-pattern")
    assert p is not None
    assert p.confidence < 0.5  # should have degraded below initial 1.0


def test_get_lineage_tree_handles_cycles(tmp_path: Path):
    reg = PatternRegistry(path=tmp_path / "reg.json")
    reg.save(
        Pattern(
            id="a",
            title="A",
            tier="gold",
            tags=[],
            domain="t",
            composite_score=0.9,
            content="a",
            lineage=["b"],
        )
    )
    reg.save(
        Pattern(
            id="b",
            title="B",
            tier="gold",
            tags=[],
            domain="t",
            composite_score=0.9,
            content="b",
            lineage=["a"],  # cycle
        )
    )
    tree = reg.get_lineage_tree("a")
    assert tree["id"] == "a"
    # Walk down — at some point we should hit the cycle marker.
    assert _find_cycle_marker(tree)


def _find_cycle_marker(tree: dict) -> bool:
    if tree.get("cycle"):
        return True
    return any(_find_cycle_marker(p) for p in tree.get("parents", []))


# ── FR-007: prompt builder mode switching ─────────────────────────────────
def test_prompt_builder_mode_switch():
    builder = PromptBuilder()
    explore = builder.build_system_prompt("exploration", [], [])
    execute = builder.build_system_prompt("execution", [], [])
    assert "EXPLORATION MODE" in explore
    assert "EXECUTION MODE" in execute
    assert "inspiration, not constraints" in explore
    assert "Ensure determinism" in execute
    assert explore != execute


def test_prompt_builder_injects_constraints_as_hard_rules():
    builder = PromptBuilder()
    prompt = builder.build_system_prompt(
        "exploration", [], ["LLM does NOT execute SQL"]
    )
    assert "LLM does NOT execute SQL" in prompt


# ── FR-002 + FR-003 + FR-004: engine isolation ───────────────────────────
def test_exploration_engine_parses_mock_output(temp_registry: PatternRegistry):
    llm = MockLLMClient()
    engine = ExplorationEngine(llm_client=llm, pattern_registry=temp_registry)
    exp = Experiment(
        id="t1",
        title="t",
        description="t",
        mode="exploration",
        context_patterns=[],
        prompt="p",
        max_alternatives=2,
    )
    out = engine.run(exp)
    assert len(out.alternatives) >= 1
    assert out.mode == "exploration"


def test_evaluation_engine_clamps_out_of_range_scores():
    llm = MockLLMClient(
        evaluation_payload={
            "scores": {
                "reusability": 1.5,  # out of range — will be clamped
                "governance": -0.2,
                "determinism": 0.9,
                "simplicity": 0.8,
                "novelty": 0.7,
            },
            "rationale": "Test clamping behaviour.",
        }
    )
    engine = EvaluationEngine(llm_client=llm)
    from schemas import ExplorationOutput

    fake_output = ExplorationOutput(
        experiment_id="clamp-test",
        mode="exploration",
        alternatives=[],
        raw_response="{}",
    )
    result = engine.evaluate(fake_output)
    assert result.scores["reusability"] == 1.0
    assert result.scores["governance"] == 0.0


def test_promotion_thresholds_boundary_values():
    engine = PromotionEngine()
    from schemas import EvaluationResult

    def decide(composite: float) -> str:
        result = EvaluationResult(
            experiment_id="t",
            scores={dim: composite for dim in
                    ("reusability", "governance", "determinism", "simplicity", "novelty")},
            composite=composite,
            rationale="t",
        )
        return engine.promote(result).tier

    # Boundary values from the spec
    assert decide(0.849) == "silver"
    assert decide(0.85) == "gold"
    assert decide(0.599) == "rejected"
    assert decide(0.60) == "silver"


# ── FR-006: end-to-end pipeline ───────────────────────────────────────────
def test_pipeline_dry_run_does_not_write_registry(
    tmp_path: Path, high_score_llm: MockLLMClient
):
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)

    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=True,
        llm_client=high_score_llm,
        registry=registry,
        index_path=tmp_path / "index.json.gz",
    )

    assert summary["tier"] == "gold"
    assert summary["registered"] is False
    assert registry.get_by_id("example-experiment-v1") is None


def test_pipeline_registers_gold_pattern(
    tmp_path: Path, high_score_llm: MockLLMClient
):
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)

    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=False,
        llm_client=high_score_llm,
        registry=registry,
        index_path=tmp_path / "index.json.gz",
    )

    assert summary["registered"] is True
    saved = registry.get_by_id("example-experiment-v1")
    assert saved is not None
    assert saved.tier == "gold"


def test_pipeline_rejected_pattern_not_registered(
    tmp_path: Path, low_score_llm: MockLLMClient
):
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)

    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=False,
        llm_client=low_score_llm,
        registry=registry,
        index_path=tmp_path / "index.json.gz",
    )

    assert summary["tier"] == "rejected"
    assert summary["registered"] is False
    assert registry.get_by_id("example-experiment-v1") is None


def test_pipeline_writes_output_files(
    tmp_path: Path, high_score_llm: MockLLMClient
):
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)

    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=True,
        llm_client=high_score_llm,
        registry=registry,
        index_path=tmp_path / "index.json.gz",
    )

    exp_path = Path(summary["exploration_output_path"])
    eval_path = Path(summary["evaluation_result_path"])
    assert exp_path.exists()
    assert eval_path.exists()
    with exp_path.open() as f:
        data = json.load(f)
    assert data["experiment_id"] == "example-experiment-v1"
