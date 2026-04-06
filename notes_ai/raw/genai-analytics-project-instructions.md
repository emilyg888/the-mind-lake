# GenAI-Augmented Enterprise Analytics — Project Instructions

> **Dev environment:** MacBook Pro M5, 32 GB unified memory · Python 3.12 (miniconda `dev` env) · `.venv` at project root
> **AI prototyping pattern:** LM Studio (local) → Amazon Bedrock (production) — same code, config swap only

---

## Purpose & Objectives

Drive the **ideation and rapid prototyping** of a multi-domain enterprise analytics platform
augmented with generative AI. Move fast from architecture concept → working prototype →
iterative refinement using AWS-native services, with all local inference handled by LM Studio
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

SignalDesk established the standard: **LM Studio as the local inference server** running
**Qwen2.5-14B-Instruct (Q6_K, ~12.1 GB)**, consumed via the OpenAI-compatible REST API.
This project follows the same pattern.

### Why this works on M5/32 GB

- Q6_K quant sits comfortably in unified memory with headroom for data processing
- LM Studio uses Apple's Metal backend — full GPU acceleration, no CUDA required
- OpenAI-compatible endpoint means zero vendor lock-in
- Identical client code points at LM Studio locally or Bedrock in production — one config change

### Local dev config (mirrors SignalDesk)

```python
# config.py — local / prototyping phase
LM_STUDIO = {
    "base_url":        "http://localhost:1234/v1",
    "api_key":         "lm-studio",          # arbitrary string, LM Studio ignores it
    "analysis_model":  "qwen2.5-14b-instruct",
    "temperature":     0.2,
    "max_tokens":      1200,
}
```

```python
# Reusable inference client — same pattern as SignalDesk ai_analyst.py
from openai import OpenAI
from pipeline.config import LM_STUDIO

client = OpenAI(
    base_url=LM_STUDIO["base_url"],
    api_key=LM_STUDIO["api_key"],
)

def call_model(system_prompt: str, user_prompt: str) -> str:
    resp = client.chat.completions.create(
        model=LM_STUDIO["analysis_model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=LM_STUDIO["temperature"],
        max_tokens=LM_STUDIO["max_tokens"],
    )
    return resp.choices[0].message.content.strip()
```

### Production config (Bedrock — one-line swap)

```python
# config.py — AWS production phase
# Switch base_url + model; all call_model() code stays identical
from anthropic import AnthropicBedrock

bedrock_client = AnthropicBedrock(region_name="us-east-1")

# OR use langchain-aws for drop-in OpenAI-compatible surface:
from langchain_aws import ChatBedrockConverse
llm = ChatBedrockConverse(model="anthropic.claude-sonnet-4-6")
```

> **Rule:** Never add raw `transformers` / HuggingFace pipeline calls to this project.
> Keep all model access behind a local REST server (LM Studio) or cloud endpoint (Bedrock).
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
| 2   | **LM Studio inference module**           | Model integration — reusable `call_model()` wrapping the OpenAI-compatible client     |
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

**LM Studio setup** (same as SignalDesk):

1. Download LM Studio → load `Qwen2.5-14B-Instruct Q6_K` (already on your machine)
2. Start the local server on `localhost:1234`
3. Add LM Studio to Login Items so it's available when the pipeline runs

**Key constraint:** Test Bedrock API calls against real AWS endpoints from day one —
there is no local Bedrock emulator. Use a dev AWS account with model access enabled.

---

## Ideation Process Guidelines

- **Use Claude / Qwen2.5 as a thought partner during design** — feed it your domain model
  and ask it to surface edge cases, data quality risks, or alternative architectures before
  you build. Don't wait until implementation to involve the model.
- **Prototype in notebooks first** — Jupyter + `openai` client against LM Studio is the
  fastest way to validate a prompt/pipeline concept before committing to production code shape.
- **One spike per session** — timebox each prototyping session to a single architectural
  question. Document outcome (worked / didn't work / open questions) before moving on.
- **Capture decisions as ADRs** — lightweight Architecture Decision Records in `/docs/adr/`.
  A 5-line ADR per decision prevents revisiting settled questions.
- **Always prompt for structured output** — use JSON responses for anything feeding a
  downstream system. Same pattern as SignalDesk `ai_analyst.py` and `sentiment.py`.

---

## Prompting Patterns for Analytics Tasks

Apply these patterns when building LM Studio or Bedrock prompts inside pipelines:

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
- [ ] At least one LM Studio-powered natural language query returning a structured, data-backed answer
- [ ] Clear migration path documented: LM Studio config → Bedrock config (one change)
- [ ] Infrastructure defined as CDK (not click-ops)
- [ ] Cost guardrails in place (Bedrock token budgets, Redshift Serverless auto-pause)
- [ ] JSON parse failure handling on every model call (no unhandled exceptions)
- [ ] One stakeholder-ready demo slice

---

## Migration Checklist: LM Studio → Bedrock

When the prototype is ready to harden for production:

- [ ] Replace `LM_STUDIO` config block with `BEDROCK` config block
- [ ] Swap `openai.OpenAI(base_url=...)` client for `langchain_aws.ChatBedrockConverse` or Anthropic Bedrock SDK
- [ ] Enable Bedrock Model Invocation Logging for prompt/response audit trail
- [ ] Add IAM role with least-privilege Bedrock permissions to CDK stack
- [ ] Set token budget guardrails per pipeline stage
- [ ] Run existing unit tests against Bedrock endpoint to verify parity

---

_Maintained alongside the SignalDesk project. Both projects share the same M5/32GB dev
environment and the same LM Studio → cloud inference migration pattern._

