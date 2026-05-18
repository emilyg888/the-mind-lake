# Architecture

## 1. Purpose

The Mind Lake is a local-first Python pipeline for turning experiment prompts into reusable patterns. It explores alternatives with an LLM, evaluates them against a rubric, promotes successful results into a flat-file registry, and preserves outputs for review.

## 2. Current System Shape

The repository is a single-package Python application with a CLI entry point in `orchestrator/run_experiment.py`. Runtime state is stored in files rather than a database:

- experiment definitions live in `experiments/`
- certified patterns live in `patterns/registry.json`
- optional retrieval index is built from that registry
- run outputs are written to `outputs/exploration/` and `outputs/evaluation/`

The runtime now defaults to a local Ollama server for LLM and embedding calls, but supports a deterministic mock provider for tests and offline smoke runs.

## 3. Component Map

| Component | Path | Responsibility | Key dependencies |
|---|---|---|---|
| CLI orchestrator | `orchestrator/run_experiment.py` | Parses CLI args, wires dependencies, runs the end-to-end pipeline, writes outputs | `argparse`, `rich`, `patterns`, `exploration`, `evaluation`, `promotion`, `llm` |
| Experiment loader | `orchestrator/experiment_loader.py` | Loads and validates YAML experiments into typed models | `pyyaml`, `schemas` |
| LLM abstraction | `llm/` | Defines `LLMClient`, `OllamaClient`, and `MockLLMClient` | stdlib HTTP, `json` |
| Exploration stack | `exploration/` | Prompt building, vector indexing, semantic retrieval, policy filtering, context injection, exploration generation | `llm`, `patterns`, `schemas`, `numpy` |
| Evaluation engine | `evaluation/engine.py` | Scores generated alternatives across five rubric dimensions using an LLM-as-judge prompt | `llm`, `schemas` |
| Promotion engine | `promotion/engine.py` | Applies deterministic threshold rules to produce `gold`, `silver`, or `rejected` decisions | `schemas` |
| Pattern registry | `patterns/registry.py` | Flat-file pattern persistence, duplicate checks, confidence updates, lineage traversal | `json`, file locking, `schemas` |
| Schemas | `schemas/` | Pydantic models for experiments, patterns, exploration output, evaluation, promotion, and retrieval state | `pydantic` |
| Tests | `tests/` | End-to-end, regression, retrieval, and Ollama client coverage | `pytest` |

## 4. Runtime Flow

```text
Experiment YAML
→ load and validate
→ load pattern registry
→ optionally load/build retrieval index
→ retrieve and inject relevant pattern context
→ run exploration generation
→ persist exploration JSON
→ run evaluation scoring
→ persist evaluation JSON
→ run deterministic promotion
→ optionally update registry and index
→ print run summary
```

## 5. Data Flow

- Input enters through a YAML experiment file such as `experiments/example_experiment.yaml`.
- `PatternRegistry` loads `patterns/registry.json` into typed `Pattern` objects.
- If retrieval is enabled, `PatternIndexer` builds or loads a vector index derived from registry content and `SemanticRetriever` filters results through a policy gate.
- `ConfidenceWeightedInjector` converts retrieved patterns into a bounded context block for the exploration prompt.
- `ExplorationEngine` requests alternatives from the configured `LLMClient`.
- `EvaluationEngine` sends exploration output back through the same abstraction for structured scoring.
- The orchestrator writes JSON outputs to `outputs/exploration/<experiment-id>.json` and `outputs/evaluation/<experiment-id>.json`.
- If the run is not a dry run and the decision is not rejected, the promoted pattern is written back to `patterns/registry.json` and the index is updated.

## 6. Configuration

Primary execution is via CLI flags on `python -m orchestrator.run_experiment`.

Important runtime options:

- `--provider` with `ollama` or `mock`
- `--host` for the Ollama server URL
- `--model` for the generation model
- `--embed-model` for the embedding model
- `--dry-run` to skip registry writes
- `--no-index` to disable retrieval/index activity
- `--top-k` and `--token-budget` to tune retrieval and context injection

Supported environment variables:

- `MIND_LAKE_LLM_PROVIDER`
- `MIND_LAKE_OLLAMA_HOST`
- `OLLAMA_HOST`
- `MIND_LAKE_OLLAMA_MODEL`
- `OLLAMA_MODEL`
- `MIND_LAKE_OLLAMA_EMBED_MODEL`
- `OLLAMA_EMBED_MODEL`

No secrets are checked into the repository. The default local runtime expects a reachable Ollama server at `http://localhost:11434`.

## 7. Testing and SIT

Automated tests are implemented with `pytest`.

Housekeeping SIT commands:

- `uv run pytest`
- `uv run python -m orchestrator.run_experiment --experiment experiments/example_experiment.yaml --dry-run --provider mock --no-index`

Exact results are recorded in `design/issues-pending-review.md`.

## 8. Deployment / Execution

This repository is currently structured for local execution rather than packaged deployment:

1. install the project and dev dependencies
2. run the CLI against an experiment file
3. use `--provider mock` for deterministic offline validation or default to Ollama for local inference

There is no checked-in CI workflow or production deployment definition in the repository at this time.

## 9. Governance / Operational Notes

- The LLM is used for generation and evaluation, not for direct side effects.
- Promotion thresholds are deterministic and centralized in `promotion/engine.py`.
- Pattern lineage and confidence history are recorded in the registry model.
- Retrieval governance is enforced outside the prompt via the policy enforcement point and context injector flow.
- Registry writes are atomic and lock-guarded to reduce corruption risk.
- Run outputs are file-based and easy to inspect, but the repository currently relies on manual review rather than automated CI gates.

## 10. Known Gaps

Open issues and review items are tracked in `design/issues-pending-review.md`.
