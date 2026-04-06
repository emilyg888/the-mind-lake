"""LLM client abstraction — swappable interface for local/cloud providers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class LLMResponse:
    """Uniform LLM response wrapper."""

    text: str
    model: str = "unknown"


class LLMClient(ABC):
    """Abstract LLM client. Concrete implementations wrap OpenAI,
    Anthropic, LM Studio, Bedrock, or a deterministic mock.

    Engines depend on this interface — never on a concrete SDK.
    """

    @abstractmethod
    def complete(self, system: str, user: str) -> LLMResponse:
        """Send a system + user prompt and return the completion text.

        Args:
            system: System prompt defining role, mode, and rules.
            user: User prompt (the experiment task).

        Returns:
            LLMResponse containing the generated text.
        """
        raise NotImplementedError

    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for ``text``.

        Not marked abstract so provider implementations that only support
        completion don't have to stub it. The default raises
        NotImplementedError; subclasses may override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement embed(). "
            "Provide an embedding-capable client or pass an explicit "
            "embed_fn to the indexer."
        )

    @property
    def embed_model(self) -> str:
        """Identifier of the embedding model used by :meth:`embed`."""
        return f"{type(self).__name__}-embed"


class MockLLMClient(LLMClient):
    """Deterministic mock LLM for tests and --dry-run.

    Behaviour can be controlled in two ways:

    1. Pass `exploration_payload` / `evaluation_payload` dicts — the mock
       returns JSON-serialised payloads that match the engines' parsers.
    2. Pass a `responder` callable `(system, user) -> str` for custom logic.

    When neither is provided, the mock falls back to a generic, schema-valid
    response so the pipeline can run end-to-end without network access.
    """

    def __init__(
        self,
        exploration_payload: dict | None = None,
        evaluation_payload: dict | None = None,
        responder: Callable[[str, str], str] | None = None,
        model: str = "mock-llm-v1",
        embed_dim: int = 64,
    ) -> None:
        self._exploration_payload = exploration_payload
        self._evaluation_payload = evaluation_payload
        self._responder = responder
        self._model = model
        self._embed_dim = embed_dim
        self.call_log: list[tuple[str, str]] = []
        self.embed_calls: int = 0

    def complete(self, system: str, user: str) -> LLMResponse:
        self.call_log.append((system, user))

        if self._responder is not None:
            return LLMResponse(text=self._responder(system, user), model=self._model)

        # Auto-detect which engine is calling based on system prompt markers.
        if "EVALUATION" in system.upper() or "rubric" in system.lower():
            payload = self._evaluation_payload or self._default_evaluation()
            return LLMResponse(text=json.dumps(payload), model=self._model)

        payload = self._exploration_payload or self._default_exploration()
        return LLMResponse(text=json.dumps(payload), model=self._model)

    # ── embedding ──────────────────────────────────────────────────────
    def embed(self, text: str) -> list[float]:
        """Deterministic pseudo-random unit vector derived from ``text``.

        Same input always produces the same vector, which makes the mock
        usable for index building, retrieval, and reproducible tests.
        """
        self.embed_calls += 1
        seed_bytes = hashlib.sha256(text.encode("utf-8")).digest()
        seed_int = int.from_bytes(seed_bytes[:8], "big")
        rng = random.Random(seed_int)
        raw = [rng.gauss(0.0, 1.0) for _ in range(self._embed_dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    @property
    def embed_model(self) -> str:
        return f"mock-embed-d{self._embed_dim}"

    @staticmethod
    def _default_exploration() -> dict:
        return {
            "alternatives": [
                {
                    "title": "Mock Alternative A",
                    "description": "A deterministic placeholder alternative "
                    "suitable for dry-runs and tests.",
                    "trade_offs": [
                        "Pro: deterministic",
                        "Con: not creative",
                    ],
                },
                {
                    "title": "Mock Alternative B",
                    "description": "A second placeholder alternative to exercise "
                    "list handling in the pipeline.",
                    "trade_offs": ["Pro: simple", "Con: trivial"],
                },
            ]
        }

    @staticmethod
    def _default_evaluation() -> dict:
        return {
            "scores": {
                "reusability": 0.8,
                "governance": 0.85,
                "determinism": 0.9,
                "simplicity": 0.75,
                "novelty": 0.6,
            },
            "rationale": (
                "Deterministic mock evaluation. All dimensions are scored with "
                "placeholder values within the valid [0.0, 1.0] range. This "
                "mock is suitable for pipeline validation and dry-runs only."
            ),
        }
