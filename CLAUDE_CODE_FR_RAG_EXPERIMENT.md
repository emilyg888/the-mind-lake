# Claude Code Feature Requests — RAG for AI Lab Pipeline

## Derived from live experiment: `rag-for-ai-lab-pipeline-v1`

> Source experiment run: 2026-04-06
> 2 Gold patterns promoted · 3 Silver patterns registered
> Recommended pattern: Alt 5 — Confidence-weighted context injection (composite 0.86)

---

## FR-RAG-001 — Pattern Indexer

**Title:** Build the RAG ingestion pipeline — chunk, embed, and index `registry.json`

**Why this FR exists:**
The experiment produced 5 architecture alternatives. Two were promoted to Gold. Those patterns now need to be retrievable by future experiments through semantic search, not just tag matching. The current registry (FR-005) only supports `search(tags)`. This is insufficient — Alt 2's hybrid retrieval and Alt 5's confidence-weighted injection both require an embedding index.

**Request:**
Implement `exploration/indexer.py`:

```python
class PatternIndexer:
    def __init__(self, registry: PatternRegistry, embed_fn: Callable[[str], list[float]]): ...

    def build_index(self) -> VectorIndex: ...
    def update_index(self, pattern: Pattern) -> None: ...
    def save_index(self, path: str = "patterns/index.json") -> None: ...
    def load_index(self, path: str = "patterns/index.json") -> VectorIndex: ...
```

The indexer:

1. Iterates all patterns in registry
2. Constructs a text representation per pattern:
   `"{title}. {content}. Tags: {tags}. Domain: {domain}. Tier: {tier}."`
3. Calls `embed_fn` to produce a float vector (1536-dim for OpenAI, 1024-dim for Anthropic)
4. Stores: `{pattern_id, tier, tags, domain, composite_score, confidence, vector}`

```python
class VectorIndex(BaseModel):
    entries: list[IndexEntry]
    embed_model: str
    built_at: datetime

class IndexEntry(BaseModel):
    pattern_id: str
    tier: str
    tags: list[str]
    domain: str
    composite_score: float
    confidence: float
    vector: list[float]
```

`embed_fn` is injected — never hardcoded. Default: use the same abstract `LLMClient` from FR-002 with an `embed(text) -> list[float]` method.

**Acceptance criteria:**

- `build_index()` produces one entry per pattern in registry
- `update_index()` adds or replaces a single entry (called after each promotion)
- Index is persisted as `patterns/index.json` (gzip-compressed JSON, not binary)
- `embed_fn` is swappable — tested with a mock that returns random unit vectors

---

## FR-RAG-002 — Semantic Retriever with Governance Gate (implements Alt 2 — Silver)

**Title:** Hybrid vector + metadata filter retriever with external PEP

**Why this FR exists:**
Alt 2 (composite 0.83, Silver) won the governance dimension clearly (0.90). The PEP-as-filter-gate design directly implements the Mind Lake's architecture principle: "Policy Enforcement Point is external to the LLM." This is the baseline retriever — used in Exploration Mode where both Gold and Silver patterns are eligible.

**Request:**
Implement `exploration/retriever.py`:

```python
class SemanticRetriever:
    def __init__(self, index: VectorIndex, embed_fn: Callable, pep: PolicyEnforcementPoint): ...

    def retrieve(
        self,
        query: str,
        mode: Literal["exploration", "execution"],
        top_k: int = 10,
    ) -> list[RetrievedPattern]: ...
```

Pipeline per `retrieve()` call:

```
1. Embed query → query_vector
2. Cosine similarity: query_vector vs all index entries → ranked list
3. PEP filter (external, before LLM sees anything):
   - exploration mode → allow gold + silver
   - execution mode  → allow gold only
4. Return top_k after filtering
```

```python
class PolicyEnforcementPoint:
    def filter(
        self,
        candidates: list[IndexEntry],
        mode: str,
    ) -> list[IndexEntry]: ...

class RetrievedPattern(BaseModel):
    pattern_id: str
    pattern: Pattern        # full pattern object from registry
    similarity: float       # cosine score 0.0–1.0
    tier: str
    allowed_by_pep: bool
```

**Critical:** PEP is a separate class, not inline logic inside `SemanticRetriever`. This keeps it auditable, replaceable, and testable in isolation.

**Acceptance criteria:**

- Execution mode never returns Silver or Raw patterns
- `allowed_by_pep: False` entries are logged but not returned to the caller
- Cosine similarity is computed in pure NumPy — no vector DB dependency
- `top_k` is applied after PEP filter, not before (filter first, then truncate)
- Unit test: execution mode with a Silver-heavy index returns only Gold entries

---

## FR-RAG-003 — Confidence-weighted Context Injector (implements Alt 5 — Gold)

**Title:** Inject pattern context weighted by confidence score with context budget management

**Why this FR exists:**
Alt 5 scored the highest composite (0.86, Gold) and is the recommended implementation. It directly extends FR-009's confidence tracking into the retrieval layer — high-confidence patterns get full text injection, lower-confidence patterns get summary injection. This prevents a degraded pattern from consuming the same context budget as a battle-tested one.

**Request:**
Implement `exploration/context_injector.py`:

```python
class ConfidenceWeightedInjector:
    def __init__(
        self,
        registry: PatternRegistry,
        token_budget: int = 4000,      # max tokens for context block
        high_confidence_threshold: float = 0.85,
        summary_ratio: float = 0.3,    # fraction of full text to use for low-confidence
    ): ...

    def build_context(
        self,
        retrieved: list[RetrievedPattern],
    ) -> ContextBlock: ...
```

Injection rules:

```
For each retrieved pattern (sorted by confidence desc):
  if pattern.confidence >= high_confidence_threshold:
    inject full pattern content
    token_cost = len(content) / 4  (approx token count)
  else:
    inject summary (first N words where N = len(content) * summary_ratio)
    token_cost = len(summary) / 4

  if cumulative_token_cost > token_budget:
    stop — do not inject remaining patterns
    log which patterns were budget-truncated
```

```python
class ContextBlock(BaseModel):
    patterns_injected: list[str]       # pattern IDs, in order injected
    patterns_truncated: list[str]      # pattern IDs excluded by budget
    total_tokens_estimated: int
    content: str                       # formatted string ready for system prompt
    built_at: datetime
```

**Acceptance criteria:**

- `content` is formatted as a readable block, not raw JSON — use the prompt builder format from FR-007
- Patterns injected in confidence-descending order (most reliable context first)
- `patterns_truncated` is logged at WARNING level so operators can tune `token_budget`
- `summary_ratio` is configurable, not hardcoded — defaults to 0.3
- Test: a 10-pattern index with mixed confidence produces correct full/summary split

---

## FR-RAG-004 — BM25 Deterministic Retriever (implements Alt 3 — Silver)

**Title:** Zero-infra sparse retrieval for execution mode determinism

**Why this FR exists:**
Alt 3 (composite 0.84, Silver) scored highest on determinism (0.97) and simplicity (0.95). In Execution Mode, where determinism is mandatory, BM25 guarantees that the same query always returns the same patterns. This is the fallback retriever used when no embedding model is available (e.g. local / air-gapped environments).

**Request:**
Implement `exploration/bm25_retriever.py`:

```python
class BM25Retriever:
    def __init__(
        self,
        registry: PatternRegistry,
        pep: PolicyEnforcementPoint,
        k1: float = 1.5,
        b: float = 0.75,
    ): ...

    def build_corpus(self) -> None: ...   # call once after registry load
    def retrieve(
        self,
        query: str,
        mode: str,
        top_k: int = 5,
    ) -> list[RetrievedPattern]: ...
```

Corpus construction: each pattern is a document. Fields indexed:

- `title` (weight 2×)
- `content` (weight 1×)
- `tags` joined as space-separated string (weight 1.5×)
- `domain` (weight 1×)

Use `rank-bm25` Python package. No vector embeddings. No external API calls.

**Acceptance criteria:**

- Same query + same registry produces identical ranked list every run
- PEP filter applied identically to `SemanticRetriever` (same class, same behaviour)
- `build_corpus()` must be called before first `retrieve()` — raises `RuntimeError` if not
- Works with zero network access (for air-gapped local environments)
- Test: determinism test — run same query 3 times, assert all results are identical

---

## FR-RAG-005 — Re-ranking Layer (implements Alt 4 — Silver)

**Title:** LLM-as-judge re-ranker on top of vector retrieval

**Why this FR exists:**
Alt 4 (composite 0.79, Silver) scored highest on novelty (0.90) — re-using the evaluation engine as a retrieval quality gate is a genuinely new pattern not seen in standard RAG pipelines. It's Silver (not Gold) due to the 2× LLM call cost, but it becomes valuable when context quality matters more than latency (e.g. Gold pattern certification runs).

**Request:**
Implement `exploration/reranker.py`:

```python
class EvaluationReranker:
    def __init__(
        self,
        base_retriever: SemanticRetriever,
        eval_engine: EvaluationEngine,
        candidate_pool: int = 20,    # retrieve this many, rerank to top_k
    ): ...

    def retrieve(
        self,
        query: str,
        mode: str,
        top_k: int = 5,
    ) -> list[RetrievedPattern]: ...
```

Pipeline:

```
1. SemanticRetriever.retrieve(query, mode, top_k=candidate_pool)  → 20 candidates
2. EvaluationEngine scores each candidate on:
   - relevance to query   (new dimension, not in standard eval)
   - reusability
   - governance
3. Re-rank by composite of these 3 dimensions
4. Return top_k
```

The `relevance` dimension is added only in re-ranking context — it measures how well the pattern addresses the query, not the pattern's intrinsic quality.

**Acceptance criteria:**

- Re-ranker is a drop-in replacement for `SemanticRetriever` — same `retrieve()` signature
- LLM call count logged per invocation (for cost tracking)
- `candidate_pool` must be > `top_k` — raises `ValueError` if not
- Test: compare re-ranked order vs base retrieval order — assert they differ on at least 1 position when using mock LLM with seeded scores

---

## FR-RAG-006 — Retriever Factory & Config

**Title:** Switch between retrievers via config without code changes

**Why this FR exists:**
The experiment produced 3 retrievers (Semantic, BM25, Re-ranking) at different tiers. The orchestrator needs to select the right one based on environment and mode — local dev uses BM25 (no embeddings needed), production exploration uses Semantic, Gold certification runs use Re-ranking.

**Request:**
Implement `exploration/retriever_factory.py`:

```python
class RetrieverConfig(BaseModel):
    strategy: Literal["semantic", "bm25", "reranking"]
    top_k: int = 5
    token_budget: int = 4000
    high_confidence_threshold: float = 0.85
    reranking_candidate_pool: int = 20

def build_retriever(
    config: RetrieverConfig,
    registry: PatternRegistry,
    index: VectorIndex | None,
    llm_client: LLMClient | None,
    pep: PolicyEnforcementPoint,
) -> SemanticRetriever | BM25Retriever | EvaluationReranker: ...
```

Config is loaded from `config.yaml` in the repo root. Example:

```yaml
retriever:
  strategy: semantic # semantic | bm25 | reranking
  top_k: 5
  token_budget: 4000
  high_confidence_threshold: 0.85
  reranking_candidate_pool: 20
```

**Acceptance criteria:**

- `bm25` strategy works with `llm_client=None` and `index=None`
- `semantic` strategy raises `ValueError` if `index` is None
- `reranking` strategy raises `ValueError` if `llm_client` is None
- Factory is the only place that instantiates retrievers — no `import` of concrete retriever classes outside this file

---

## FR-RAG-007 — Updated Orchestrator Integration

**Title:** Wire RAG pipeline into `run_experiment.py`

**Why this FR exists:**
The original `run_experiment.py` (FR-006) passes the full registry as context. Now that we have retrievers, the exploration engine should fetch only _relevant_ patterns for each experiment — not dump the entire registry into the prompt.

**Request:**
Update `orchestrator/run_experiment.py` pipeline to:

```
1. Load experiment YAML
2. Load pattern registry
3. Load (or build) vector index                 ← NEW
4. Build retriever from config                  ← NEW
5. Retrieve relevant patterns for experiment    ← NEW (replaces full registry load)
6. Build context block via ConfidenceWeightedInjector  ← NEW
7. Run Exploration Engine (with retrieved context, not full registry)
8. Capture output → /exploration/{id}.json
9. Run Evaluation Engine
10. Capture result → /evaluation/{id}.json
11. Run Promotion Engine
12. If not rejected:
    a. Update Pattern Registry
    b. Update Vector Index                      ← NEW
13. Print summary report
```

Updated summary report:

```
┌─────────────────────────────────────────────────────┐
│  Experiment:  rag-for-ai-lab-pipeline-v1            │
│  Mode:        exploration                           │
│  Retriever:   semantic (top_k=5)                    │
│  Patterns in: 8 total · 5 retrieved · 2 injected   │
│  Tokens used: 1,842 / 4,000 budget                 │
│  Composite:   0.86                                  │
│  Tier:        GOLD ✓                               │
│  Registered:  yes · index updated                   │
└─────────────────────────────────────────────────────┘
```

**Acceptance criteria:**

- `patterns_truncated` from `ContextBlock` is printed in the summary if non-empty
- `--no-index` flag skips index build/update (for fast local runs)
- Index is rebuilt from scratch if `patterns/index.json` is missing
- Elapsed time is reported per step, including index build time

---

## FR-RAG-008 — RAG Regression Tests

**Title:** Ensure retrieval quality doesn't degrade as registry grows

**Why this FR exists:**
As more experiments run and more patterns are promoted, the retriever must continue to return the most relevant patterns — not just the most recently added ones. Regression tests lock in the expected retrieval behaviour on the seed registry.

**Request:**
Add to `tests/test_regression.py`:

```python
def test_semantic_retriever_returns_relevant_patterns():
    # Given: seed registry (3 Gold patterns from brain.md)
    # When: query = "governed AI pipeline with external policy enforcement"
    # Then: "governed-ai-pipeline-pattern" is in top-3 results
    ...

def test_bm25_is_deterministic():
    # Given: same query run 3 times
    # Assert: results list is identical each run
    ...

def test_pep_blocks_silver_in_execution_mode():
    # Given: index with Gold + Silver patterns
    # When: retrieve(mode="execution")
    # Assert: no Silver patterns in results
    ...

def test_confidence_injector_respects_budget():
    # Given: 10 patterns, token_budget=500
    # Assert: total_tokens_estimated <= 500
    # Assert: patterns_truncated is non-empty
    ...

def test_index_updates_after_promotion():
    # Given: empty index
    # When: a Gold pattern is registered
    # Assert: index has 1 entry with correct tier and confidence
    ...
```

**Acceptance criteria:**

- All tests use mock embed_fn (no live API calls)
- Tests run in < 10 seconds
- No test touches the live `patterns/registry.json`

---

## Implementation Order for Claude Code

```
FR-RAG-001  Pattern Indexer
  └─ FR-RAG-002  Semantic Retriever + PEP
       ├─ FR-RAG-003  Confidence-weighted Injector   ← implement first (Gold)
       ├─ FR-RAG-004  BM25 Retriever                 ← implement second (determinism)
       ├─ FR-RAG-005  Re-ranking Layer               ← implement last (2× LLM cost)
       └─ FR-RAG-006  Retriever Factory
            └─ FR-RAG-007  Orchestrator integration
                 └─ FR-RAG-008  Regression tests
```

---

## Experiment Metadata (for registry.json)

Two patterns written to registry from this run:

```json
[
  {
    "id": "rag-semantic-layer-first-v1",
    "title": "Semantic-layer-first RAG",
    "tier": "gold",
    "tags": ["rag", "semantic-layer", "governance", "ai-architecture"],
    "domain": "retrieval",
    "composite_score": 0.85,
    "confidence": 1.0,
    "evaluation_count": 1,
    "score_history": [0.85],
    "lineage": ["governed-ai-pipeline-pattern"],
    "version": 1
  },
  {
    "id": "rag-confidence-weighted-injection-v1",
    "title": "Confidence-weighted context injection",
    "tier": "gold",
    "tags": ["rag", "context-management", "confidence", "token-budget"],
    "domain": "retrieval",
    "composite_score": 0.86,
    "confidence": 1.0,
    "evaluation_count": 1,
    "score_history": [0.86],
    "lineage": ["exploration-vs-execution-mode-pattern"],
    "version": 1
  }
]
```
