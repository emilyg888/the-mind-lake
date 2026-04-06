# Exploration vs Execution Mode Pattern

type: pattern tags: \[ai-architecture, workflow, ideation, governance,
modes\] domain: workflow intent: hybrid maturity: gold

------------------------------------------------------------------------

## Core idea

AI systems (and your workflow) must support **two distinct modes**:

-   **Exploration Mode** → maximise idea surface area and novelty\
-   **Execution Mode** → maximise correctness, governance, and
    repeatability

Switching modes deliberately prevents: - over-constraining creativity -
under-governing production outputs

------------------------------------------------------------------------

## Pattern / structure

User Intent → Select Mode → Exploration or Execution

------------------------------------------------------------------------

## Exploration Mode

Purpose: - expand thinking - discover alternatives

Inputs: - gold + silver + open questions

Behaviour: - challenge assumptions - propose new ideas

------------------------------------------------------------------------

## Execution Mode

Purpose: - reliable outputs - enforce governance

Inputs: - gold only

Behaviour: - deterministic - structured

------------------------------------------------------------------------

## Prompt templates

Exploration: "Use context as inspiration, not constraints."

Execution: "Use only certified patterns. Ensure determinism."

------------------------------------------------------------------------

## Key insight

Creativity and correctness require different operating modes.
