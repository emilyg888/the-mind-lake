# The Mind Lake

## Overview

The Mind Lake is a Python pipeline for turning experiment prompts into reusable AI patterns. It runs a controlled loop of exploration, evaluation, and promotion, then stores certified results in a flat-file pattern registry.

## Architecture Summary

The system is file-based and local-first:

- experiment inputs come from YAML files in `experiments/`
- exploration and evaluation run through the `LLMClient` abstraction
- the default local provider is Ollama with `qwen2.5:14b`
- promoted patterns are stored in `patterns/registry.json`
- runtime outputs are written to `outputs/exploration/` and `outputs/evaluation/`

## Repository Structure

- `orchestrator/`: CLI entry point and pipeline wiring
- `exploration/`: retrieval, context injection, prompt building, and idea generation
- `evaluation/`: LLM-as-judge scoring
- `promotion/`: deterministic tiering rules
- `patterns/`: flat-file pattern registry
- `schemas/`: Pydantic models
- `experiments/`: example experiment definitions
- `tests/`: regression, pipeline, retrieval, and client tests
- `notes_ai/`: architecture and pattern notes
- `design/`: architecture and review-tracking documents

## Setup

```bash
pip install -e .[dev]
```

For local Ollama runs:

```bash
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
```

## Run

Mock-provider smoke run:

```bash
python -m orchestrator.run_experiment \
  --experiment experiments/example_experiment.yaml \
  --dry-run \
  --provider mock \
  --no-index
```

Local Ollama run:

```bash
python -m orchestrator.run_experiment \
  --experiment experiments/local_ai_pipeline_alternatives.yaml \
  --dry-run
```

## Test / SIT

```bash
uv run pytest
uv run python -m orchestrator.run_experiment \
  --experiment experiments/example_experiment.yaml \
  --dry-run \
  --provider mock \
  --no-index
```

## Configuration

Key CLI flags:

- `--provider` (`ollama` or `mock`)
- `--host`
- `--model`
- `--embed-model`
- `--dry-run`
- `--no-index`

Supported environment variables:

- `MIND_LAKE_LLM_PROVIDER`
- `MIND_LAKE_OLLAMA_HOST`
- `OLLAMA_HOST`
- `MIND_LAKE_OLLAMA_MODEL`
- `OLLAMA_MODEL`
- `MIND_LAKE_OLLAMA_EMBED_MODEL`
- `OLLAMA_EMBED_MODEL`

## Documentation

- Architecture: `design/architecture.md`
- Pending review issues: `design/issues-pending-review.md`

## Current Status

The repository is runnable locally, defaults to Ollama for live inference, and supports deterministic mock-based validation for offline testing. Housekeeping documentation was refreshed on 2026-05-18.
