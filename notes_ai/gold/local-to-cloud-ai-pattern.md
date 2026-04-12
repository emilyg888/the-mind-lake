# Local-to-Cloud AI Pattern

type: pattern tags: \[ai-architecture, portability, local-to-cloud,
bedrock, ollama\] domain: architecture intent: execution maturity:
gold

------------------------------------------------------------------------

## Core idea

Design AI systems so that **the execution layer can be swapped (local ↔
cloud) without changing business logic**.

-   Local: Ollama (local REST endpoint)
-   Cloud: Amazon Bedrock (or equivalent)

> Same pipeline, same prompts, same contracts --- different endpoint.

------------------------------------------------------------------------

## When to use

-   prototyping locally with intent to scale
-   avoiding vendor lock-in
-   building reproducible pipelines across environments
-   ensuring parity between dev and prod

------------------------------------------------------------------------

## When NOT to use

-   systems tightly coupled to a specific model SDK
-   experimental scripts without intent to scale
-   environments where cloud-only constraints apply from day one

------------------------------------------------------------------------

## Pattern / structure

``` text
Application / Pipeline Logic
   ↓
Inference Client (provider abstraction)
   ↓
Config Switch
   ├── Local (Ollama)
   └── Cloud (Bedrock / managed LLM)
```

------------------------------------------------------------------------

## Steps

1.  **Standardise client interface**
    -   Keep model access behind a single client abstraction
2.  **Encapsulate config**
    -   `base_url`, `model`, `embed_model`, `temperature`, `max_tokens`
3.  **Local setup**
    -   Ollama serving model `qwen2.5:14b`
    -   endpoint: `http://localhost:11434`
4.  **Cloud setup**
    -   Bedrock client (e.g., `ChatBedrockConverse` or Anthropic SDK)
    -   same function signatures for calls
5.  **Keep call sites identical**
    -   all model calls go through a single function (e.g.,
        `call_model()`)
6.  **Validate parity**
    -   run same prompts locally and in cloud
    -   compare structure and quality

------------------------------------------------------------------------

## Example

### Local (Ollama)

``` python
from llm import OllamaClient

client = OllamaClient(
    host="http://localhost:11434",
    model="qwen2.5:14b",
    embed_model="nomic-embed-text",
)

def call_model(system, user):
    return client.complete(system, user).text
```

### Cloud (Bedrock)

``` python
from langchain_aws import ChatBedrockConverse

llm = ChatBedrockConverse(model="anthropic.claude-sonnet-4-6")

def call_model(system, user):
    return llm.invoke([("system", system), ("user", user)]).content
```

------------------------------------------------------------------------

## Key principles

-   **Interface stability \> model choice**
-   **Config-driven execution**
-   **No direct model SDK usage in business logic**
-   **All calls routed through a single abstraction layer**

------------------------------------------------------------------------

## Trade-offs

**Pros** - seamless migration from local to cloud - reduced vendor
lock-in - faster iteration locally - consistent developer experience

**Cons** - abstraction layer adds initial setup - slight differences in
model behaviour may require tuning - cloud costs must be managed

------------------------------------------------------------------------

## Related patterns

-   Local AI Pipeline Pattern
-   Governed AI Pipeline Pattern
-   Exploration vs Execution Mode Pattern

------------------------------------------------------------------------

## Key insight

> If your AI system requires code changes to switch environments,\
> the architecture is too tightly coupled.

------------------------------------------------------------------------

## Why this matters

This pattern enables: - rapid local experimentation - production-ready
design from day one - scalable, portable AI systems
