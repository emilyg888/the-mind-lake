# Local-to-Cloud AI Pattern

type: pattern tags: \[ai-architecture, portability, local-to-cloud,
bedrock, lm-studio\] domain: architecture intent: execution maturity:
gold

------------------------------------------------------------------------

## Core idea

Design AI systems so that **the execution layer can be swapped (local ↔
cloud) without changing business logic**.

-   Local: LM Studio (OpenAI-compatible endpoint)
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
Inference Client (OpenAI-compatible interface)
   ↓
Config Switch
   ├── Local (LM Studio)
   └── Cloud (Bedrock / managed LLM)
```

------------------------------------------------------------------------

## Steps

1.  **Standardise client interface**
    -   Use OpenAI-compatible API (e.g., `openai.OpenAI` or LangChain
        wrappers)
2.  **Encapsulate config**
    -   `base_url`, `api_key`, `model`, `temperature`, `max_tokens`
3.  **Local setup**
    -   LM Studio running model (e.g., Qwen2.5-14B-Instruct)
    -   endpoint: `http://localhost:1234/v1`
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

### Local (LM Studio)

``` python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

def call_model(system, user):
    resp = client.chat.completions.create(
        model="qwen2.5-14b-instruct",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    return resp.choices[0].message.content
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
