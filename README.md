# 🌊 The Mind Lake

A self-improving pattern system that converts experience into reusable
intelligence and applies it through adaptive AI-assisted workflows.

## Pipeline

```
Experiment  →  Exploration  →  Evaluation  →  Promotion  →  Registry
  (YAML)       (LLM ideas)     (LLM judge)    (thresholds)   (JSON)
```

1. **Experiment** — declarative YAML describing the task, mode, context, constraints
2. **Exploration** — LLM generates alternatives using registry patterns as context
3. **Evaluation** — LLM scores each alternative across 5 dimensions (0.0–1.0)
4. **Promotion** — deterministic tier rules (Gold ≥ 0.85, Silver ≥ 0.60, else Rejected)
5. **Registry** — persistent store of certified patterns (`patterns/registry.json`)

## Modes

- **Exploration Mode** — gold + silver as inspiration, generate alternatives, surface trade-offs
- **Execution Mode** — gold only, deterministic, enforce governance

## Repo Layout

```
the-mind-lake/
├── schemas/          Pydantic data models (Experiment, Pattern, Output, Result...)
├── llm/              LLMClient abstraction + OllamaClient + MockLLMClient
├── patterns/         PatternRegistry + registry.json (seeded with 3 gold patterns)
├── exploration/      ExplorationEngine + PromptBuilder
├── evaluation/       EvaluationEngine (LLM-as-judge, 5-dim rubric)
├── promotion/        PromotionEngine (deterministic tier rules)
├── orchestrator/     run_experiment.py CLI
├── experiments/      YAML experiment definitions
├── outputs/          Runtime exploration/ and evaluation/ JSON
├── tests/            pytest suite (pipeline + regression)
├── brain.md          Portable context (identity + behaviour rules)
└── pyproject.toml
```

## Quick start

```bash
# Install
pip install -e .

# Start Ollama and pull the local model
ollama pull qwen2.5:14b

# Optional: pull a dedicated embedding model for semantic retrieval
ollama pull nomic-embed-text

# Run an experiment (dry-run skips registry writes)
python -m orchestrator.run_experiment \
    --experiment experiments/local_ai_pipeline_alternatives.yaml \
    --dry-run

# If qwen2.5:14b is your only Ollama model, skip semantic retrieval
python -m orchestrator.run_experiment \
    --experiment experiments/local_ai_pipeline_alternatives.yaml \
    --dry-run \
    --no-index

# Run the test suite
pytest
```

The CLI now defaults to Ollama at `http://localhost:11434` with
`qwen2.5:14b` for generation and `nomic-embed-text` for retrieval.
Override with `--host`, `--model`, `--embed-model`, or the matching
`MIND_LAKE_...` / `OLLAMA_...` environment variables.

## Design principles

- **No SQL in LLM** — pure Python / file I/O
- **LLM is swappable** — depend on `LLMClient` abstract interface
- **Pydantic v2 everywhere** — all data structures validated
- **No global state** — dependencies injected via constructors
- **Rich CLI output** — coloured logs, progress, summary tables
