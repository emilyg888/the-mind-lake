# Fraud Detection Use Case — TheRollingPipelines

type: use_case  
tags: [fraud, anomaly-detection, evaluation, self-evolving]  
domain: banking  
intent: execution  
maturity: gold

---

## Core idea

A self-evolving fraud detection system that evaluates multiple detection strategies and converges on the best-performing approach using empirical evidence.

---

## Problem

Detect fraudulent SME banking transactions using synthetic data while ensuring:

- realistic behaviour
- explainability
- governed execution
- continuous improvement

---

## Approach

Pipeline:

Generate → Detect → Evaluate → Compare → Promote

Components:

- Dataset generators (v1–v3)
- Fraud detectors (v1–v6)
- Selector (pattern routing)
- Evaluator (F1-based scoring)
- Promotion (EMA confidence update)

---

## Results

- Best-performing detector: rule-based (v1)
- F1 score: ~0.892
- 6 alternative approaches tested and rejected
- ML baseline tied but did not outperform rules

---

## Key insight

The performance ceiling is **informational, not algorithmic**.

Improvement requires:

- richer features
- temporal coherence
- graph-based signals

Not:

- new rules
- new models

---

## Why this matters

Demonstrates:

- self-evolving AI system
- automated hypothesis testing
- pattern-driven architecture
- deterministic governance

---

## Next steps

- feature engineering (account-level density, sequence position)
- graph-based fraud detection
- fraud explanation layer
