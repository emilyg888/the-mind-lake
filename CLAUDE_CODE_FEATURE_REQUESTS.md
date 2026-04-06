# AI Lab Framework — Claude Code Feature Requests

## The Mind Lake: Self-Improving Pattern System

> Blueprint source: `ai_lab_framework.md`, `brain.md`, `exploration-vs-execution-mode-pattern.md`
> Build target: `/the-mind-lake/` monorepo

---

## FR-000 — Repository Scaffold

**Title:** Initialise the Mind Lake monorepo structure

**Context:**
The entire system lives inside `/the-mind-lake/`. All engines, patterns, and orchestration must be co-located so the repo is the single source of truth.

**Request:**
Create the following directory and file scaffold:

```
/the-mind-lake/
├── exploration/
│   ├── __init__.py
│   └── engine.py
├── evaluation/
│   ├── __init__.py
│   └── engine.py
├── promotion/
│   ├── __init__.py
│   └── engine.py
├── patterns/
│   ├── registry.json          ← live pattern store
│   └── schema.json            ← pattern schema definition
├── orchestrator/
│   ├── __init__.py
│   └── run_experiment.py      ← main entrypoint
├── experiments/
│   └── example_experiment.yaml
├── tests/
│   └── test_pipeline.py
├── brain.md                   ← portable context (copied from project)
├── pyproject.toml
└── README.md
```

**Acceptance criteria:**

- All `__init__.py` files are present so modules are importable
- `pyproject.toml` declares dependencies: `pydantic`, `pyyaml`, `openai` (or `anthropic`), `rich`
- `README.md` explains the pipeline: Experiment → Exploration → Evaluation → Promotion → Registry

---

## FR-001 — Experiment Definition Schema

**Title:** Declarative, reproducible experiment YAML schema

**Context:**
Each experiment must be declarative so it can be replayed identically. It is the entry-point to the entire pipeline.

**Request:**
Define a Pydantic model `Experiment` and a matching YAML schema. Fields:

```python
class Experiment(BaseModel):
    id: str                    # unique slug, e.g. "local-ai-pipeline-v1"
    title: str
    description: str
    mode: Literal["exploration", "execution"]
    context_patterns: list[str]        # pattern IDs loaded as context
    prompt: str                        # the task / question
    constraints: list[str] = []        # e.g. "no SQL in LLM", "governed only"
    max_alternatives: int = 5
    created_at: datetime = Field(default_factory=datetime.utcnow)
```

Write a loader `load_experiment(path: str) -> Experiment` that validates on load.

**Acceptance criteria:**

- Invalid YAML raises a `ValidationError` with a clear message
- `example_experiment.yaml` passes validation
- Loader is importable from `orchestrator`

---

## FR-002 — Exploration Engine

**Title:** LLM-powered idea generation engine (Exploration Mode)

**Context:**
The Exploration Engine is the creative half of the system. It operates under Exploration Mode rules: uses gold + silver patterns as inspiration (not hard constraints), generates alternatives, surfaces trade-offs.

**Request:**
Implement `exploration/engine.py`:

```python
class ExplorationEngine:
    def __init__(self, llm_client, pattern_registry: PatternRegistry): ...

    def run(self, experiment: Experiment) -> ExplorationOutput: ...
```

The engine must:

1. Load context patterns from the registry (gold + silver if mode is `exploration`; gold only if `execution`)
2. Build a system prompt from `brain.md` behaviour rules for the active mode
3. Send the experiment prompt + context to the LLM
4. Return structured `ExplorationOutput`:

```python
class ExplorationOutput(BaseModel):
    experiment_id: str
    mode: str
    alternatives: list[Alternative]   # list of ideas/architectures
    raw_response: str
    generated_at: datetime
```

**Acceptance criteria:**

- System prompt switches correctly based on `experiment.mode`
- In Exploration Mode: prompt includes `"Use context as inspiration, not constraints."`
- In Execution Mode: prompt includes `"Use only certified patterns. Ensure determinism."`
- Output is serialisable to JSON for the evaluation engine to consume

---

## FR-003 — Evaluation Engine (LLM-as-Judge)

**Title:** Score exploration outputs across five dimensions

**Context:**
The Evaluation Engine is the quality gate. It scores each alternative output on five axes, producing a composite score that drives the promotion decision.

**Request:**
Implement `evaluation/engine.py`:

```python
class EvaluationEngine:
    def __init__(self, llm_client): ...

    def evaluate(self, output: ExplorationOutput) -> EvaluationResult: ...
```

Scoring rubric — each dimension scored 0.0–1.0:

| Dimension     | Description                                                |
| ------------- | ---------------------------------------------------------- |
| `reusability` | Can this pattern be applied in other contexts?             |
| `governance`  | Does it respect constraints (no SQL in LLM, PEP external)? |
| `determinism` | Would it produce consistent outputs if re-run?             |
| `simplicity`  | Is it as simple as possible without being simplistic?      |
| `novelty`     | Does it introduce a genuinely new approach?                |

Composite score = weighted average (weights configurable, default equal).

```python
class EvaluationResult(BaseModel):
    experiment_id: str
    scores: dict[str, float]   # dimension → score
    composite: float
    rationale: str             # LLM-generated explanation
    evaluated_at: datetime
```

**Acceptance criteria:**

- Scores are always in [0.0, 1.0] — clamp and warn if LLM returns out-of-range
- `rationale` is a human-readable paragraph, not a list of bullets
- Weights are loaded from config, not hardcoded

---

## FR-004 — Promotion Engine

**Title:** Tier patterns into Gold / Silver / Rejected based on composite score

**Context:**
The Promotion Engine applies the tiering rules from the framework. It is deterministic — no LLM involved. Thresholds are enforced strictly.

**Request:**
Implement `promotion/engine.py`:

```python
class PromotionEngine:
    GOLD_THRESHOLD   = 0.85
    SILVER_THRESHOLD = 0.60

    def promote(self, result: EvaluationResult) -> PromotionDecision: ...
```

```python
class PromotionDecision(BaseModel):
    experiment_id: str
    tier: Literal["gold", "silver", "rejected"]
    composite_score: float
    reason: str
    decided_at: datetime
```

Rules:

- `composite >= 0.85` → Gold
- `0.60 <= composite < 0.85` → Silver
- `composite < 0.60` → Rejected (do not write to registry)

**Acceptance criteria:**

- Thresholds are constants, not magic numbers inline
- Rejected patterns are logged but never written to the registry
- `reason` explains which threshold was or wasn't met

---

## FR-005 — Pattern Registry

**Title:** Persist and query certified patterns in `patterns/registry.json`

**Context:**
The registry is the accumulating memory of the system. It is the Mind Lake. Every Gold and Silver pattern lands here. Future experiments load context from it.

**Request:**
Implement `patterns/registry.py`:

```python
class Pattern(BaseModel):
    id: str
    title: str
    tier: Literal["gold", "silver"]
    tags: list[str]
    domain: str
    composite_score: float
    content: str              # the pattern text / description
    lineage: list[str] = []   # IDs of parent patterns this evolved from
    version: int = 1
    created_at: datetime
    updated_at: datetime

class PatternRegistry:
    def load(self) -> list[Pattern]: ...
    def save(self, pattern: Pattern) -> None: ...
    def get_by_tier(self, tier: str) -> list[Pattern]: ...
    def get_by_id(self, id: str) -> Pattern | None: ...
    def search(self, tags: list[str]) -> list[Pattern]: ...
```

Storage: flat `registry.json` (list of Pattern objects). Use file locking for write safety.

**Acceptance criteria:**

- Duplicate IDs are rejected with a clear error
- `search(tags)` returns patterns matching ANY of the supplied tags
- `lineage` field enables pattern evolution tracking (FR-009)
- Seed the registry with the three existing Gold patterns from `brain.md`:
  - `local-ai-pipeline-pattern`
  - `governed-ai-pipeline-pattern`
  - `exploration-vs-execution-mode-pattern`

---

## FR-006 — Orchestrator (run_experiment.py)

**Title:** End-to-end pipeline controller

**Context:**
`run_experiment.py` is the single command that runs the full pipeline: load → explore → evaluate → promote → register. It is the operator's interface.

**Request:**
Implement `orchestrator/run_experiment.py` as a CLI using `argparse` or `typer`:

```
python run_experiment.py --experiment experiments/my_experiment.yaml [--dry-run]
```

Pipeline steps (in order):

```
1. Load & validate experiment YAML          (FR-001)
2. Load pattern registry                    (FR-005)
3. Run Exploration Engine                   (FR-002)
4. Capture output to /exploration/{id}.json
5. Run Evaluation Engine                    (FR-003)
6. Capture result to /evaluation/{id}.json
7. Run Promotion Engine                     (FR-004)
8. If not rejected → update Pattern Registry (FR-005)
9. Print summary report to stdout
```

`--dry-run` flag runs steps 1–7 but skips step 8 (no registry mutation).

Summary report (use `rich` table):

```
┌─────────────────────────────────────┐
│  Experiment: local-ai-pipeline-v1   │
│  Mode:       exploration            │
│  Composite:  0.91                   │
│  Tier:       GOLD ✓                 │
│  Registered: yes                    │
└─────────────────────────────────────┘
```

**Acceptance criteria:**

- Each pipeline step logs its start/end with elapsed time
- On any step failure, the run stops and prints which step failed and why
- Output JSON files are written even on promotion rejection (for audit)
- `--dry-run` produces identical output except "Registered: no (dry-run)"

---

## FR-007 — Exploration Mode Prompt Builder

**Title:** Dynamic system prompt construction from brain.md rules

**Context:**
The system prompt is not static — it is constructed from the active mode's behaviour rules, the loaded context patterns, and any experiment constraints. This is what makes the LLM behave like the Mind Lake expects.

**Request:**
Implement `exploration/prompt_builder.py`:

```python
class PromptBuilder:
    def build_system_prompt(
        self,
        mode: Literal["exploration", "execution"],
        context_patterns: list[Pattern],
        constraints: list[str],
    ) -> str: ...
```

Exploration Mode system prompt structure:

1. Identity block (from `brain.md` Core Identity)
2. Mode declaration: `"You are in EXPLORATION MODE."`
3. Behaviour rules: use inspiration not constraints, generate alternatives, surface trade-offs
4. Context patterns (gold + silver): presented as reference material
5. Experiment constraints (if any)
6. Output format instruction: return N alternatives, each with title + description + trade-offs

Execution Mode system prompt structure:

1. Identity block
2. Mode declaration: `"You are in EXECUTION MODE."`
3. Behaviour rules: deterministic, governed, gold patterns only
4. Context patterns (gold only)
5. Constraints (enforced, not optional)
6. Output format: single recommended approach with justification

**Acceptance criteria:**

- Mode switch produces meaningfully different prompts (testable via unit test)
- Context patterns are injected as a formatted block, not raw JSON
- Constraints are listed as hard rules in both modes

---

## FR-008 — Regression Test Suite

**Title:** Prevent pattern quality from degrading over time

**Context:**
As new patterns are promoted, they must not undermine existing Gold patterns. Regression testing runs the evaluation engine against all existing Gold patterns to confirm their scores remain above threshold.

**Request:**
Implement `tests/test_regression.py`:

```python
def test_all_gold_patterns_maintain_threshold():
    registry = PatternRegistry()
    gold_patterns = registry.get_by_tier("gold")
    engine = EvaluationEngine(llm_client=mock_llm())

    for pattern in gold_patterns:
        result = engine.evaluate_pattern(pattern)
        assert result.composite >= 0.85, \
            f"Gold pattern '{pattern.id}' regressed to {result.composite}"
```

Also implement:

- `test_experiment_schema_validation()` — invalid YAML raises `ValidationError`
- `test_promotion_thresholds()` — boundary values (0.849, 0.85, 0.599, 0.60) produce correct tiers
- `test_pipeline_dry_run()` — full pipeline runs without writing to registry

**Acceptance criteria:**

- All tests pass on a clean clone with `pytest`
- Regression test uses a deterministic mock LLM (not live API) for speed
- Tests run in < 5 seconds without network

---

## FR-009 — Pattern Lineage & Confidence Tracking

**Title:** Track how patterns evolve and build confidence over time

**Context:**
Advanced enhancement from section 11 of the blueprint. Patterns should know where they came from and how confident the system is in them based on repeated evaluation.

**Request:**
Extend `Pattern` model (FR-005) with:

```python
class Pattern(BaseModel):
    ...
    lineage: list[str] = []          # parent pattern IDs
    confidence: float = 1.0          # updated each re-evaluation
    evaluation_count: int = 1        # how many times evaluated
    score_history: list[float] = []  # composite scores over time
```

Implement `PatternRegistry.update_confidence(id: str, new_score: float)`:

- Appends to `score_history`
- Recalculates `confidence` as exponential moving average (α = 0.3)
- Increments `evaluation_count`

Implement `PatternRegistry.get_lineage_tree(id: str) -> dict` returning the full ancestor tree.

**Acceptance criteria:**

- Confidence degrades if a pattern consistently scores below its original tier threshold
- `score_history` is persisted across runs
- `get_lineage_tree` handles cycles gracefully (log warning, stop traversal)

---

## FR-010 — Example Experiment: Local AI Pipeline Alternatives

**Title:** Seed experiment that exercises the full system end-to-end

**Context:**
This experiment is the canonical first run — it mirrors the uploaded `Act_in_Exploration_Mode.md` task and validates the full pipeline works from YAML to registry.

**Request:**
Create `experiments/local_ai_pipeline_alternatives.yaml`:

```yaml
id: local-ai-pipeline-alternatives-v1
title: "Local AI Pipeline — Alternative Architectures"
description: >
  Explore alternative architectures to the current Local AI Pipeline pattern.
  Challenge assumptions. Surface trade-offs.
mode: exploration
context_patterns:
  - local-ai-pipeline-pattern
  - governed-ai-pipeline-pattern
  - exploration-vs-execution-mode-pattern
prompt: >
  Generate 5 alternative architectures for a governed local AI pipeline.
  Current constraints: no SQL in LLM, semantic layer required, PEP is external.
  For each alternative: name it, describe it, and state its key trade-offs.
constraints:
  - "LLM does NOT execute SQL"
  - "Policy Enforcement Point (PEP) is external to the LLM"
  - "Semantic layer defines meaning — execution layer is interchangeable"
max_alternatives: 5
```

**Acceptance criteria:**

- Running `python run_experiment.py --experiment experiments/local_ai_pipeline_alternatives.yaml` completes without error
- Output JSON files are created in `/exploration/` and `/evaluation/`
- Promotion decision is logged (tier depends on LLM quality — test with `--dry-run`)

---

## Implementation Order for Claude Code

Build in this sequence — each FR depends on the ones before it:

```
FR-000  Scaffold
  └─ FR-001  Experiment Schema
       └─ FR-005  Pattern Registry
            ├─ FR-002  Exploration Engine
            │    └─ FR-007  Prompt Builder
            ├─ FR-003  Evaluation Engine
            ├─ FR-004  Promotion Engine
            └─ FR-006  Orchestrator
                 ├─ FR-008  Regression Tests
                 ├─ FR-009  Lineage & Confidence
                 └─ FR-010  Seed Experiment
```

---

## Non-Functional Requirements (apply to all FRs)

- **No SQL in LLM** — all data operations are pure Python / file I/O
- **LLM is swappable** — depend on an abstract `LLMClient` interface, not a specific SDK
- **Pydantic everywhere** — all data structures use Pydantic v2 models
- **No global state** — all engines accept dependencies via constructor
- **Rich CLI output** — use `rich` for tables, progress, and coloured logs
- **Type hints throughout** — `mypy --strict` must pass
- **Secrets via env** — API keys from `os.environ`, never hardcoded
