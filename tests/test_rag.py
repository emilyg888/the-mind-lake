"""Tests for the RAG Gold-path components:

- FR-RAG-001 PatternIndexer
- FR-RAG-002 PolicyEnforcementPoint + SemanticRetriever
- FR-RAG-003 ConfidenceWeightedInjector
- FR-RAG-007 Orchestrator integration
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from exploration import (
    ConfidenceWeightedInjector,
    PatternIndexer,
    PolicyEnforcementPoint,
    SemanticRetriever,
)
from llm import MockLLMClient
from orchestrator.run_experiment import run_pipeline
from patterns import PatternRegistry
from schemas import Pattern, RetrievedPattern


EXAMPLE_YAML = (
    Path(__file__).resolve().parent.parent / "experiments" / "example_experiment.yaml"
)


# ── fixtures ───────────────────────────────────────────────────────────────
def _make_pattern(
    pid: str,
    tier: str = "gold",
    confidence: float = 1.0,
    content: str = "pattern body",
    tags: list[str] | None = None,
) -> Pattern:
    return Pattern(
        id=pid,
        title=f"Pattern {pid}",
        tier=tier,  # type: ignore[arg-type]
        tags=tags or [],
        domain="test",
        composite_score=0.9,
        content=content,
        confidence=confidence,
    )


@pytest.fixture()
def mixed_registry(tmp_path: Path) -> PatternRegistry:
    """Registry with 2 gold + 2 silver patterns of varying confidence."""
    reg = PatternRegistry(path=tmp_path / "registry.json")
    reg.save(_make_pattern("gold-high", tier="gold", confidence=0.95))
    reg.save(_make_pattern("gold-low", tier="gold", confidence=0.55))
    reg.save(_make_pattern("silver-high", tier="silver", confidence=0.90))
    reg.save(_make_pattern("silver-low", tier="silver", confidence=0.40))
    return reg


# ── FR-RAG-001: indexer ───────────────────────────────────────────────────
def test_indexer_builds_one_entry_per_pattern(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    assert len(index.entries) == 4
    ids = {e.pattern_id for e in index.entries}
    assert ids == {"gold-high", "gold-low", "silver-high", "silver-low"}
    # Each vector is unit-length (within float tolerance)
    for e in index.entries:
        norm_sq = sum(x * x for x in e.vector)
        assert abs(norm_sq - 1.0) < 1e-6


def test_indexer_update_replaces_existing_entry(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    new_pattern = _make_pattern("new-id", tier="gold")
    mixed_registry.save(new_pattern)
    updated = indexer.update_index(index, new_pattern)
    assert len(updated.entries) == 5
    assert any(e.pattern_id == "new-id" for e in updated.entries)


def test_indexer_save_and_load_roundtrip(
    mixed_registry: PatternRegistry, tmp_path: Path
):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    idx_path = tmp_path / "index.json.gz"
    indexer.save_index(index, idx_path)
    assert idx_path.exists()
    # Verify it's gzip-compressed JSON
    with gzip.open(idx_path, "rt") as f:
        data = json.load(f)
    assert "entries" in data
    # Load and compare
    loaded = indexer.load_index(idx_path)
    assert len(loaded.entries) == len(index.entries)


def test_indexer_uses_swappable_embed_fn(mixed_registry: PatternRegistry):
    call_count = {"n": 0}

    def fake_embed(text: str) -> list[float]:
        call_count["n"] += 1
        # Return a trivial unit vector so the indexer accepts it.
        return [1.0, 0.0, 0.0]

    indexer = PatternIndexer(
        registry=mixed_registry, embed_fn=fake_embed, embed_model="custom"
    )
    index = indexer.build_index()
    assert call_count["n"] == 4
    assert index.embed_model == "custom"


# ── FR-RAG-002: PEP + retriever ───────────────────────────────────────────
def test_pep_allows_gold_and_silver_in_exploration():
    pep = PolicyEnforcementPoint()
    # Build fake IndexEntries via the retriever pipeline
    llm = MockLLMClient()
    registry = PatternRegistry(path=Path("/tmp/test_pep_reg.json"))
    registry.path.write_text("[]")
    registry.save(_make_pattern("g", tier="gold"))
    registry.save(_make_pattern("s", tier="silver"))
    indexer = PatternIndexer(registry=registry, embed_fn=llm.embed)
    index = indexer.build_index()

    allowed_explore = pep.filter(index.entries, "exploration")
    assert len(allowed_explore) == 2

    allowed_execute = pep.filter(index.entries, "execution")
    assert len(allowed_execute) == 1
    assert allowed_execute[0].tier == "gold"


def test_pep_rejects_unknown_mode():
    pep = PolicyEnforcementPoint()
    with pytest.raises(ValueError, match="Unknown mode"):
        pep.filter([], "bogus")


def test_semantic_retriever_top_k_applied_after_pep(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=mixed_registry,
    )

    # Execution mode should only return Gold, regardless of top_k
    results = retriever.retrieve("any query", mode="execution", top_k=10)
    assert all(r.tier == "gold" for r in results)
    assert len(results) == 2  # 2 gold patterns in the fixture


def test_semantic_retriever_top_k_is_applied(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=mixed_registry,
    )
    results = retriever.retrieve("query", mode="exploration", top_k=2)
    assert len(results) == 2


def test_semantic_retriever_empty_index_returns_empty():
    llm = MockLLMClient()
    reg = PatternRegistry(path=Path("/tmp/test_empty_reg.json"))
    reg.path.write_text("[]")
    indexer = PatternIndexer(registry=reg, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=reg,
    )
    assert retriever.retrieve("q", "exploration", top_k=5) == []


def test_retrieved_pattern_carries_full_pattern_object(
    mixed_registry: PatternRegistry,
):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=mixed_registry,
    )
    results = retriever.retrieve("query", mode="exploration", top_k=4)
    assert len(results) == 4
    for r in results:
        assert isinstance(r, RetrievedPattern)
        assert isinstance(r.pattern, Pattern)
        assert r.allowed_by_pep is True


# ── FR-RAG-003: confidence-weighted injector ─────────────────────────────
def test_injector_full_text_for_high_confidence(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=mixed_registry,
    )
    retrieved = retriever.retrieve("q", "exploration", top_k=4)

    injector = ConfidenceWeightedInjector(
        registry=mixed_registry,
        token_budget=100_000,
        high_confidence_threshold=0.85,
    )
    block = injector.build_context(retrieved)

    # All 4 should fit in the 100k budget
    assert len(block.patterns_injected) == 4
    assert not block.patterns_truncated
    # Low-confidence patterns (0.55, 0.40) should have "(summary" marker
    assert "summary" in block.content
    # High-confidence patterns (0.95, 0.90) should NOT be summarised
    # Check that "gold-high" content appears in full (it has "pattern body")
    assert "pattern body" in block.content


def test_injector_orders_by_confidence_descending(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=mixed_registry,
    )
    retrieved = retriever.retrieve("q", "exploration", top_k=4)
    injector = ConfidenceWeightedInjector(
        registry=mixed_registry, token_budget=100_000
    )
    block = injector.build_context(retrieved)

    # Expected order by confidence: gold-high(0.95), silver-high(0.90),
    # gold-low(0.55), silver-low(0.40)
    assert block.patterns_injected == [
        "gold-high",
        "silver-high",
        "gold-low",
        "silver-low",
    ]


def test_injector_respects_token_budget(mixed_registry: PatternRegistry):
    llm = MockLLMClient()
    indexer = PatternIndexer(registry=mixed_registry, embed_fn=llm.embed)
    index = indexer.build_index()
    retriever = SemanticRetriever(
        index=index,
        embed_fn=llm.embed,
        pep=PolicyEnforcementPoint(),
        registry=mixed_registry,
    )
    retrieved = retriever.retrieve("q", "exploration", top_k=4)

    # Budget of 10 tokens → only 1 pattern should fit (the shortest)
    injector = ConfidenceWeightedInjector(
        registry=mixed_registry, token_budget=10
    )
    block = injector.build_context(retrieved)

    # At most a few patterns should fit; the rest must appear in truncated
    total_candidates = len(block.patterns_injected) + len(block.patterns_truncated)
    assert total_candidates == 4
    assert len(block.patterns_truncated) >= 1
    assert block.total_tokens_estimated <= 10


def test_injector_rejects_bad_params(mixed_registry: PatternRegistry):
    with pytest.raises(ValueError):
        ConfidenceWeightedInjector(registry=mixed_registry, token_budget=0)
    with pytest.raises(ValueError):
        ConfidenceWeightedInjector(
            registry=mixed_registry, high_confidence_threshold=1.5
        )
    with pytest.raises(ValueError):
        ConfidenceWeightedInjector(registry=mixed_registry, summary_ratio=0.0)


def test_injector_empty_retrieved_returns_placeholder(
    mixed_registry: PatternRegistry,
):
    injector = ConfidenceWeightedInjector(registry=mixed_registry)
    block = injector.build_context([])
    assert block.patterns_injected == []
    assert block.patterns_truncated == []
    assert "no context patterns injected" in block.content


# ── FR-RAG-007: orchestrator integration ─────────────────────────────────
def test_rag_pipeline_runs_dry_run_end_to_end(tmp_path: Path):
    """Full dry-run: loads index from scratch, retrieves, injects, writes
    output files, skips registry writes."""
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)
    registry.save(_make_pattern("gold-1", tier="gold", confidence=0.95))
    registry.save(_make_pattern("gold-2", tier="gold", confidence=0.92))

    high_score_llm = MockLLMClient(
        evaluation_payload={
            "scores": {
                "reusability": 0.9,
                "governance": 0.9,
                "determinism": 0.9,
                "simplicity": 0.9,
                "novelty": 0.9,
            },
            "rationale": "High scores all round.",
        }
    )

    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=True,
        llm_client=high_score_llm,
        registry=registry,
        index_path=tmp_path / "index.json.gz",
        top_k=5,
    )

    assert summary["tier"] == "gold"
    assert summary["registered"] is False
    assert summary["retrieved_count"] == 2
    assert "gold-1" in summary["patterns_injected"]
    assert summary["tokens_estimated"] > 0


def test_rag_pipeline_no_index_flag_skips_retrieval(tmp_path: Path):
    """--no-index runs the engine with an empty context."""
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)
    registry.save(_make_pattern("gold-1", tier="gold"))

    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=True,
        llm_client=MockLLMClient(),
        registry=registry,
        no_index=True,
    )
    assert summary["retrieved_count"] == 0
    assert summary["patterns_injected"] == []


def test_rag_pipeline_persists_and_updates_index(tmp_path: Path):
    """Successful (non-rejected) run persists both registry and index."""
    reg_file = tmp_path / "registry.json"
    reg_file.write_text("[]")
    registry = PatternRegistry(path=reg_file)
    registry.save(_make_pattern("gold-seed", tier="gold", confidence=0.95))

    high_score_llm = MockLLMClient(
        evaluation_payload={
            "scores": {
                "reusability": 0.95,
                "governance": 0.95,
                "determinism": 0.95,
                "simplicity": 0.95,
                "novelty": 0.95,
            },
            "rationale": "Excellent across the board.",
        }
    )

    index_path = tmp_path / "index.json.gz"
    summary = run_pipeline(
        experiment_path=EXAMPLE_YAML,
        dry_run=False,
        llm_client=high_score_llm,
        registry=registry,
        index_path=index_path,
    )

    assert summary["tier"] == "gold"
    assert summary["registered"] is True
    assert summary["index_updated"] is True
    assert index_path.exists()

    # Index should now contain the new pattern
    from exploration import PatternIndexer
    indexer = PatternIndexer(registry=registry, embed_fn=high_score_llm.embed)
    loaded = indexer.load_index(index_path)
    ids = {e.pattern_id for e in loaded.entries}
    assert "example-experiment-v1" in ids
