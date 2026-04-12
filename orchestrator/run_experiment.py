"""Orchestrator CLI — end-to-end pipeline controller.

Usage:
    python -m orchestrator.run_experiment \
        --experiment experiments/my_experiment.yaml [--dry-run]

Pipeline steps:
    1. Load & validate experiment YAML           (FR-001)
    2. Load pattern registry                     (FR-005)
    3. Run Exploration Engine                    (FR-002)
    4. Capture output to outputs/exploration/{id}.json
    5. Run Evaluation Engine                     (FR-003)
    6. Capture result to outputs/evaluation/{id}.json
    7. Run Promotion Engine                      (FR-004)
    8. If not rejected → update Pattern Registry (FR-005)
    9. Print summary report to stdout
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from evaluation import EvaluationEngine
from exploration import (
    ConfidenceWeightedInjector,
    DEFAULT_INDEX_PATH,
    ExplorationEngine,
    PatternIndexer,
    PolicyEnforcementPoint,
    SemanticRetriever,
)
from llm import LLMClient, MockLLMClient, OllamaClient
from orchestrator.experiment_loader import load_experiment
from patterns import DuplicatePatternError, PatternRegistry
from promotion import PromotionEngine
from schemas import (
    ContextBlock,
    EvaluationResult,
    Experiment,
    ExplorationOutput,
    Pattern,
    PromotionDecision,
    VectorIndex,
)

# ── paths ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
EXPLORATION_DIR = OUTPUTS_DIR / "exploration"
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"

console = Console()

DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:14b"
DEFAULT_OLLAMA_EMBED_MODEL = "nomic-embed-text"


# ── step helper ───────────────────────────────────────────────────────────
def _step(name: str):
    """Decorator-style context manager for timing and logging pipeline steps."""

    class _Ctx:
        def __enter__(self):
            console.log(f"[bold cyan]▶[/bold cyan] {name} …")
            self.start = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb):
            elapsed = time.perf_counter() - self.start
            if exc is None:
                console.log(
                    f"[bold green]✓[/bold green] {name} [dim]({elapsed:.2f}s)[/dim]"
                )
            else:
                console.log(
                    f"[bold red]✗[/bold red] {name} failed after {elapsed:.2f}s: {exc}"
                )
            return False  # never swallow exceptions

    return _Ctx()


# ── core pipeline ─────────────────────────────────────────────────────────
def run_pipeline(
    experiment_path: Path,
    dry_run: bool,
    llm_client: LLMClient | None = None,
    registry: PatternRegistry | None = None,
    *,
    no_index: bool = False,
    index_path: Path | None = None,
    top_k: int = 5,
    token_budget: int = 4000,
    high_confidence_threshold: float = 0.85,
) -> dict:
    """Run the full RAG-enabled pipeline. Returns a summary dict.

    Args:
        experiment_path: Path to the YAML experiment file.
        dry_run: If True, skip registry + index updates.
        llm_client: Injected LLMClient. Defaults to MockLLMClient so the
            pipeline always works without network access.
        registry: Injected PatternRegistry. Defaults to the on-disk one.
        no_index: Skip index build/load/update (fast local runs).
        index_path: Override the default index file location.
        top_k: Number of patterns to retrieve per experiment.
        token_budget: Context-block token budget for the injector.
        high_confidence_threshold: Confidence above which full pattern
            text is injected (otherwise a summary is used).
    """
    EXPLORATION_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    llm_client = llm_client or MockLLMClient()
    registry = registry or PatternRegistry()
    index_path = index_path or DEFAULT_INDEX_PATH

    # 1. Load & validate experiment
    with _step("Load experiment YAML"):
        experiment: Experiment = load_experiment(experiment_path)

    # 2. Load pattern registry
    with _step("Load pattern registry"):
        _all_patterns = registry.load()
        total_patterns = len(_all_patterns)
        console.log(f"  Registry contains {total_patterns} patterns.")

    # 3. Load or build vector index  (NEW)
    index: VectorIndex | None = None
    indexer: PatternIndexer | None = None
    if not no_index:
        indexer = PatternIndexer(
            registry=registry,
            embed_fn=llm_client.embed,
            embed_model=llm_client.embed_model,
        )
        with _step("Load or build vector index"):
            try:
                index = indexer.load_index(index_path)
                console.log(
                    f"  Loaded index from {index_path.name} "
                    f"({len(index.entries)} entries)."
                )
            except FileNotFoundError:
                console.log(
                    f"  [yellow]Index file not found — rebuilding from registry.[/yellow]"
                )
                index = indexer.build_index()
                if not dry_run:
                    indexer.save_index(index, index_path)

    # 4. Retrieve relevant patterns  (NEW)
    retrieved: list = []
    if index is not None and index.entries:
        with _step("Retrieve relevant patterns"):
            retriever = SemanticRetriever(
                index=index,
                embed_fn=llm_client.embed,
                pep=PolicyEnforcementPoint(),
                registry=registry,
            )
            retrieved = retriever.retrieve(
                query=experiment.prompt,
                mode=experiment.mode,
                top_k=top_k,
            )
            console.log(
                f"  Retrieved {len(retrieved)} pattern(s) of {len(index.entries)} indexed."
            )

    # 5. Build context block via injector  (NEW)
    with _step("Build context block"):
        injector = ConfidenceWeightedInjector(
            registry=registry,
            token_budget=token_budget,
            high_confidence_threshold=high_confidence_threshold,
        )
        context_block: ContextBlock = injector.build_context(retrieved)
        console.log(
            f"  Injected {len(context_block.patterns_injected)} "
            f"(~{context_block.total_tokens_estimated} tokens). "
            f"Truncated: {len(context_block.patterns_truncated)}."
        )

    # 6. Run Exploration Engine (with retrieved context, not full registry)
    with _step("Run Exploration Engine"):
        exploration = ExplorationEngine(
            llm_client=llm_client, pattern_registry=registry
        )
        exploration_output: ExplorationOutput = exploration.run(
            experiment,
            context_content_override=context_block.content,
        )
        console.log(
            f"  Generated {len(exploration_output.alternatives)} alternative(s)."
        )

    # 7. Capture exploration output
    with _step("Capture exploration output"):
        exploration_path = EXPLORATION_DIR / f"{experiment.id}.json"
        _write_json(exploration_path, exploration_output.model_dump(mode="json"))
        console.log(f"  → {exploration_path.relative_to(ROOT)}")

    # 8. Run Evaluation Engine
    with _step("Run Evaluation Engine"):
        evaluation = EvaluationEngine(llm_client=llm_client)
        evaluation_result: EvaluationResult = evaluation.evaluate(exploration_output)
        console.log(
            f"  Composite score: [bold]{evaluation_result.composite:.3f}[/bold]"
        )

    # 9. Capture evaluation result
    with _step("Capture evaluation result"):
        evaluation_path = EVALUATION_DIR / f"{experiment.id}.json"
        _write_json(evaluation_path, evaluation_result.model_dump(mode="json"))
        console.log(f"  → {evaluation_path.relative_to(ROOT)}")

    # 10. Run Promotion Engine
    with _step("Run Promotion Engine"):
        promotion = PromotionEngine()
        decision: PromotionDecision = promotion.promote(evaluation_result)
        console.log(f"  Decision: [bold]{decision.tier.upper()}[/bold]")

    # 11. Update registry + index (unless dry-run or rejected)
    registered = False
    index_updated = False
    if decision.tier == "rejected":
        console.log("[yellow]↷[/yellow] Rejected — not written to registry.")
    elif dry_run:
        console.log("[yellow]↷[/yellow] Dry-run — skipping registry + index update.")
    else:
        with _step("Update pattern registry"):
            new_pattern = _register_new_pattern(
                registry=registry,
                experiment=experiment,
                exploration=exploration_output,
                evaluation=evaluation_result,
                decision=decision,
            )
            registered = True

        # Update the vector index with the new pattern too.
        if not no_index and indexer is not None and index is not None and new_pattern is not None:
            with _step("Update vector index"):
                index = indexer.update_index(index, new_pattern)
                indexer.save_index(index, index_path)
                index_updated = True

    # 12. Summary report
    _print_summary(
        experiment=experiment,
        decision=decision,
        registered=registered,
        dry_run=dry_run,
        total_patterns=total_patterns,
        retrieved_count=len(retrieved),
        context_block=context_block,
        retriever_strategy="semantic" if index is not None else "none",
        top_k=top_k,
        index_updated=index_updated,
    )

    return {
        "experiment_id": experiment.id,
        "mode": experiment.mode,
        "composite": decision.composite_score,
        "tier": decision.tier,
        "registered": registered,
        "index_updated": index_updated,
        "retrieved_count": len(retrieved),
        "patterns_injected": context_block.patterns_injected,
        "patterns_truncated": context_block.patterns_truncated,
        "tokens_estimated": context_block.total_tokens_estimated,
        "exploration_output_path": str(exploration_path),
        "evaluation_result_path": str(evaluation_path),
    }


# ── helpers ───────────────────────────────────────────────────────────────
def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, default=str)


def _register_new_pattern(
    registry: PatternRegistry,
    experiment: Experiment,
    exploration: ExplorationOutput,
    evaluation: EvaluationResult,
    decision: PromotionDecision,
) -> Pattern | None:
    """Convert a successful run into a Pattern and persist it.

    The pattern id is derived from the experiment id. If it already exists,
    we update confidence & score history instead of rejecting the run.
    Returns the newly-saved Pattern (or the updated existing one) so the
    caller can feed it to the vector indexer.
    """
    existing = registry.get_by_id(experiment.id)
    if existing is not None:
        return registry.update_confidence(experiment.id, decision.composite_score)

    content_lines = [
        f"Experiment: {experiment.title}",
        experiment.description.strip(),
        "",
        "Alternatives produced:",
    ]
    for i, alt in enumerate(exploration.alternatives, 1):
        content_lines.append(f"  {i}. {alt.title} — {alt.description}")
    content = "\n".join(content_lines)

    pattern = Pattern(
        id=experiment.id,
        title=experiment.title,
        tier=decision.tier,  # type: ignore[arg-type]  # rejected handled above
        tags=[],
        domain="experiment-derived",
        composite_score=decision.composite_score,
        content=content,
        lineage=experiment.context_patterns,
        confidence=decision.composite_score,
        evaluation_count=1,
        score_history=[decision.composite_score],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    try:
        registry.save(pattern)
        return pattern
    except DuplicatePatternError:
        # Race with a parallel run — fall back to confidence update.
        return registry.update_confidence(experiment.id, decision.composite_score)


def _print_summary(
    experiment: Experiment,
    decision: PromotionDecision,
    registered: bool,
    dry_run: bool,
    total_patterns: int,
    retrieved_count: int,
    context_block: ContextBlock,
    retriever_strategy: str,
    top_k: int,
    index_updated: bool,
) -> None:
    tier_colour = {"gold": "yellow", "silver": "bright_white", "rejected": "red"}[
        decision.tier
    ]
    tier_symbol = {"gold": "✓", "silver": "·", "rejected": "✗"}[decision.tier]

    if registered:
        registered_str = "yes · index updated" if index_updated else "yes"
    elif dry_run and decision.tier != "rejected":
        registered_str = "no (dry-run)"
    else:
        registered_str = "no"

    injected = len(context_block.patterns_injected)
    patterns_in_str = (
        f"{total_patterns} total · {retrieved_count} retrieved · {injected} injected"
    )
    tokens_str = f"{context_block.total_tokens_estimated:,} / —"

    table = Table(show_header=False, title="Pipeline Summary", title_style="bold")
    table.add_column("Key", style="dim")
    table.add_column("Value")
    table.add_row("Experiment", experiment.id)
    table.add_row("Mode", experiment.mode)
    table.add_row("Retriever", f"{retriever_strategy} (top_k={top_k})")
    table.add_row("Patterns in", patterns_in_str)
    table.add_row("Tokens used", tokens_str)
    table.add_row("Composite", f"{decision.composite_score:.3f}")
    table.add_row(
        "Tier", f"[{tier_colour}]{decision.tier.upper()} {tier_symbol}[/{tier_colour}]"
    )
    table.add_row("Registered", registered_str)
    console.print()
    console.print(table)

    if context_block.patterns_truncated:
        console.print(
            "[yellow]⚠ Patterns truncated by token budget:[/yellow] "
            + ", ".join(context_block.patterns_truncated)
        )


def _env_or_default(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def build_llm_client(
    provider: str,
    host: str,
    model: str,
    embed_model: str | None = None,
) -> LLMClient:
    """Construct the configured LLM client for the CLI."""
    normalized_provider = provider.strip().lower()
    if normalized_provider == "mock":
        return MockLLMClient(model=model)
    if normalized_provider == "ollama":
        return OllamaClient(
            host=host,
            model=model,
            embed_model=embed_model or DEFAULT_OLLAMA_EMBED_MODEL,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


# ── CLI entry ─────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_time=False, show_path=False)],
    )

    parser = argparse.ArgumentParser(
        prog="run_experiment",
        description="Run a Mind Lake experiment end-to-end.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        type=Path,
        help="Path to an experiment YAML file.",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "mock"),
        default=_env_or_default("MIND_LAKE_LLM_PROVIDER", default=DEFAULT_LLM_PROVIDER),
        help="LLM provider to use (default: ollama).",
    )
    parser.add_argument(
        "--host",
        default=_env_or_default(
            "MIND_LAKE_OLLAMA_HOST",
            "OLLAMA_HOST",
            default=DEFAULT_OLLAMA_HOST,
        ),
        help="Ollama server URL (default: http://localhost:11434).",
    )
    parser.add_argument(
        "--model",
        default=_env_or_default(
            "MIND_LAKE_OLLAMA_MODEL",
            "OLLAMA_MODEL",
            default=DEFAULT_OLLAMA_MODEL,
        ),
        help="Model name for Ollama or mock runs (default: qwen2.5:14b).",
    )
    parser.add_argument(
        "--embed-model",
        default=_env_or_default(
            "MIND_LAKE_OLLAMA_EMBED_MODEL",
            "OLLAMA_EMBED_MODEL",
            default=DEFAULT_OLLAMA_EMBED_MODEL,
        ),
        help=(
            "Ollama embedding model for retrieval/indexing "
            "(default: nomic-embed-text)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full pipeline but skip registry + index updates.",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Skip vector index build/load/update (fast local runs).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of patterns to retrieve (default: 5).",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=4000,
        help="Context token budget for the injector (default: 4000).",
    )
    args = parser.parse_args(argv)
    llm_client = build_llm_client(
        provider=args.provider,
        host=args.host,
        model=args.model,
        embed_model=args.embed_model,
    )

    try:
        run_pipeline(
            experiment_path=args.experiment,
            dry_run=args.dry_run,
            llm_client=llm_client,
            no_index=args.no_index,
            top_k=args.top_k,
            token_budget=args.token_budget,
        )
    except Exception as e:
        console.print(f"[bold red]Pipeline failed:[/bold red] {e}")
        logging.getLogger(__name__).exception("Pipeline failure")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
