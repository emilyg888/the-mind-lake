# GenAI-Augmented Enterprise Analytics — Project Instructions

> **Dev environment:** MacBook Pro M5, 32 GB unified memory · Python 3.12 (miniconda `dev` env) · `.venv` at project root
> **AI prototyping pattern:** Ollama (local) → Amazon Bedrock (production) — same code, config swap only

---

## Purpose & Objectives

Drive the **ideation and rapid prototyping** of a multi-domain enterprise analytics platform
augmented with generative AI. Move fast from architecture concept → working prototype →
iterative refinement using AWS-native services, with all local inference handled by Ollama
exactly as established in the SignalDesk project.

---

## Phase 0 — Architecture Concepts First

Resolve these before writing any code. One whiteboard session here saves days of refactoring.

**1. Domain Model**
Define analytics domains in scope (finance, ops, customer, supply chain, etc.), their data
producers and consumers, and the cadence of insight (real-time vs. batch vs. on-demand).

**2. Conceptual Data Flow**
Map the end-to-end path:

```
raw ingestion → storage tier → semantic/enrichment layer → GenAI reasoning layer → consumption surface
```

**3. Key Architectural Decisions**

| Decision             | Options to resolve                                               |
| -------------------- | ---------------------------------------------------------------- |
| Ingestion pattern    | Event-driven vs. request-driven                                  |
| Storage architecture | Medallion (Bronze/Silver/Gold) vs. domain-oriented data products |
| Governance model     | Centralised vs. federated                                        |
| Inference pattern    | Synchronous (request/response) vs. async (pipeline-triggered)    |

**4. Prototype Boundaries**
Explicitly scope what is and is not in the prototype. A focused end-to-end slice beats a
shallow multi-domain sketch every time.

---

## AI Inference Pattern (SignalDesk-aligned)

SignalDesk established the standard: **Ollama as the local inference server** running
**`qwen2.5:14b`**, consumed via a local REST API.
This project follows the same pattern.

### Why this works on M5/32 GB

- Qwen 14B fits comfortably in unified memory with headroom for data processing
- Ollama runs efficiently on Apple Silicon with Metal acceleration
- A local REST endpoint keeps the execution layer decoupled
- Identical client code points at Ollama locally or Bedrock in production — one config change

### Local dev config (mirrors SignalDesk)

```python
# config.py — local / prototyping phase
OLLAMA = {
    "base_url":        "http://localhost:11434",
    "analysis_model":  "qwen2.5:14b",
    "embedding_model": "nomic-embed-text",
    "temperature":     0.2,
    "max_tokens":      1200,
}
```

```python
# Reusable inference client — same pattern as SignalDesk ai_analyst.py
from llm import OllamaClient
from pipeline.config import OLLAMA

client = OllamaClient(
    host=OLLAMA["base_url"],
    model=OLLAMA["analysis_model"],
    embed_model=OLLAMA["embedding_model"],
)

def call_model(system_prompt: str, user_prompt: str) -> str:
    return client.complete(system_prompt, user_prompt).text
```

### Production config (Bedrock — one-line swap)

```python
# config.py — AWS production phase
# Switch base_url + model; all call_model() code stays identical
from anthropic import AnthropicBedrock

bedrock_client = AnthropicBedrock(region_name="us-east-1")

# OR use langchain-aws as the production adapter:
from langchain_aws import ChatBedrockConverse
llm = ChatBedrockConverse(model="anthropic.claude-sonnet-4-6")
```

> **Rule:** Never add raw `transformers` / HuggingFace pipeline calls to this project.
> Keep all model access behind a local REST server (Ollama) or cloud endpoint (Bedrock).
> This is the pattern SignalDesk validated — it keeps the Bedrock migration trivial.

---

## Recommended AWS Service Stack

### Ingestion & Streaming

- **Amazon Kinesis Data Streams** or **Amazon MSK** (Managed Kafka) for real-time events
- **AWS Glue** for batch ETL and schema registry

### Storage — Medallion Architecture

- **Amazon S3** as data lake backbone (`bronze/`, `silver/`, `gold/` prefixes)
- **AWS Lake Formation** for governance and fine-grained access control
- **Amazon Redshift Serverless** for the Gold/curated analytics layer

### GenAI Core — Amazon Bedrock

- Unified GenAI API surface — no model infrastructure to manage
- **Claude Sonnet** for reasoning-heavy analytics tasks (cost/performance sweet spot)
- **Bedrock Knowledge Bases** for RAG over enterprise data corpus
- **Bedrock Agents** for multi-step agentic workflows

### Semantic Layer & Orchestration

- **Amazon DataZone** for data product cataloguing and domain-oriented access
- **AWS Step Functions** for multi-step GenAI + analytics pipelines
- **Amazon EventBridge** for decoupled event routing across domains

### Consumption

- **Amazon QuickSight** (with QuickSight Q for natural language querying)
- Custom React/Next.js front-end calling Bedrock APIs for advanced chat-over-data

### Observability

- **Amazon CloudWatch + AWS X-Ray** for pipeline and GenAI latency tracing
- **Bedrock Model Invocation Logging** for prompt/response auditing

---

## Key Components to Scaffold First

Build in this order — each step unlocks the next:

| #   | Component                                | What it proves                                                                        |
| --- | ---------------------------------------- | ------------------------------------------------------------------------------------- |
| 1   | **Data ingestion stub**                  | Pipeline shape — Kinesis/S3 producer with realistic fake data (Faker or seed dataset) |
| 2   | **Ollama inference module**              | Model integration — reusable `call_model()` wrapping the local inference client         |
| 3   | **Semantic enrichment pipeline**         | Data quality — Glue/Lambda job producing Gold-layer enriched dataset                  |
| 4   | **One end-to-end GenAI analytics slice** | Business value — full pipeline for the single highest-priority stakeholder question   |
| 5   | **API + consumption surface**            | Demo-ability — FastAPI (local) or QuickSight embed (AWS)                              |

> Pick the single highest-value question your stakeholders want answered (e.g. "Why did
> revenue drop in region X last week?") and build the full pipeline for that question only.
> This is your demo-able prototype.

---

## Local Dev Setup (M5 MacBook Pro)

```bash
# AWS CLI — use SSO, never long-lived keys
brew install awscli
aws configure sso

# Python — ARM64 native (matches SignalDesk Python 3.12 baseline)
# Use your existing miniconda dev env or:
brew install pyenv
pyenv install 3.12.x

pip install boto3 langchain-aws anthropic openai python-dotenv fastapi uvicorn

# Infrastructure as Code — CDK from day one, no click-ops
brew install node
npm install -g aws-cdk typescript
cdk init app --language typescript

# Local container testing (lighter than Docker Desktop on Apple Silicon)
brew install colima
colima start
brew install docker
```

**Ollama setup** (same as SignalDesk):

1. Install Ollama
2. Pull `qwen2.5:14b` with `ollama pull qwen2.5:14b`
3. Start the local server on `localhost:11434`

**Key constraint:** Test Bedrock API calls against real AWS endpoints from day one —
there is no local Bedrock emulator. Use a dev AWS account with model access enabled.

---

## Ideation Process Guidelines

- **Use Claude / Qwen2.5 as a thought partner during design** — feed it your domain model
  and ask it to surface edge cases, data quality risks, or alternative architectures before
  you build. Don't wait until implementation to involve the model.
- **Prototype in notebooks first** — Jupyter + a thin client against Ollama is the
  fastest way to validate a prompt/pipeline concept before committing to production code shape.
- **One spike per session** — timebox each prototyping session to a single architectural
  question. Document outcome (worked / didn't work / open questions) before moving on.
- **Capture decisions as ADRs** — lightweight Architecture Decision Records in `/docs/adr/`.
  A 5-line ADR per decision prevents revisiting settled questions.
- **Always prompt for structured output** — use JSON responses for anything feeding a
  downstream system. Same pattern as SignalDesk `ai_analyst.py` and `sentiment.py`.

---

## Prompting Patterns for Analytics Tasks

Apply these patterns when building Ollama or Bedrock prompts inside pipelines:

**1. Pass full data context explicitly**
Don't rely on the model to infer schema or structure. Pass field names, sample values,
and the business question directly — same approach as SignalDesk's `_build_prompt()`.

**2. Always request structured JSON output**

```python
SYSTEM_PROMPT = """You are a senior data analyst.
Respond ONLY with valid JSON — no preamble, no markdown fences.
Format: {"insight": "...", "confidence": "High|Medium|Low", "recommended_action": "..."}"""
```

**3. Use role framing**
"You are a senior data analyst reviewing anomalies in this revenue dataset.
Identify the top 3 root causes and rank them by likelihood."

**4. Chain reasoning for complex analytics**
Break multi-step analysis into sequential calls: classify anomaly type → hypothesize
causes → score each cause → recommend action. Each call is smaller, cheaper, and auditable.

**5. Always handle JSON parse failures gracefully**

````python
try:
    result = json.loads(raw.replace("```json", "").replace("```", "").strip())
except json.JSONDecodeError:
    result = _fallback_response()   # never let a model failure break the pipeline
````

---

## Prompt Engineering Reference (from your prompting guide)

| Technique                          | When to use                                                  |
| ---------------------------------- | ------------------------------------------------------------ |
| Be specific + provide context      | Always — include schema, sample data, business question      |
| Provide examples of desired output | When format matters (JSON shape, narrative style)            |
| Encourage step-by-step reasoning   | Complex multi-factor analysis                                |
| Role assignment                    | Domain-specific tasks (analyst, risk officer, data engineer) |
| Iterative refinement               | When first output is directionally right but needs tuning    |

---

## Prototype Success Criteria

Before declaring the prototype done, it must demonstrate:

- [ ] End-to-end data flow from a simulated source to a GenAI-enriched output
- [ ] At least one Ollama-powered natural language query returning a structured, data-backed answer
- [ ] Clear migration path documented: Ollama config → Bedrock config (one change)
- [ ] Infrastructure defined as CDK (not click-ops)
- [ ] Cost guardrails in place (Bedrock token budgets, Redshift Serverless auto-pause)
- [ ] JSON parse failure handling on every model call (no unhandled exceptions)
- [ ] One stakeholder-ready demo slice

---

## Migration Checklist: Ollama → Bedrock

When the prototype is ready to harden for production:

- [ ] Replace `OLLAMA` config block with `BEDROCK` config block
- [ ] Swap `OllamaClient(...)` for `langchain_aws.ChatBedrockConverse` or Anthropic Bedrock SDK
- [ ] Enable Bedrock Model Invocation Logging for prompt/response audit trail
- [ ] Add IAM role with least-privilege Bedrock permissions to CDK stack
- [ ] Set token budget guardrails per pipeline stage
- [ ] Run existing unit tests against Bedrock endpoint to verify parity

---

_Maintained alongside the SignalDesk project. Both projects share the same M5/32GB dev
environment and the same Ollama → cloud inference migration pattern._
