"""Tests for concrete LLM client implementations."""

from __future__ import annotations

import pytest

from llm import MockLLMClient, OllamaClient
from orchestrator.run_experiment import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_EMBED_MODEL,
    DEFAULT_OLLAMA_MODEL,
    build_llm_client,
)


def test_build_llm_client_returns_ollama_by_default():
    client = build_llm_client(
        provider="ollama",
        host=DEFAULT_OLLAMA_HOST,
        model=DEFAULT_OLLAMA_MODEL,
    )

    assert isinstance(client, OllamaClient)
    assert client.host == DEFAULT_OLLAMA_HOST
    assert client.model == DEFAULT_OLLAMA_MODEL
    assert client.embed_model == DEFAULT_OLLAMA_EMBED_MODEL


def test_build_llm_client_returns_mock():
    client = build_llm_client(
        provider="mock",
        host=DEFAULT_OLLAMA_HOST,
        model="mock-local",
    )

    assert isinstance(client, MockLLMClient)


def test_ollama_complete_uses_chat_endpoint(monkeypatch: pytest.MonkeyPatch):
    client = OllamaClient(host=DEFAULT_OLLAMA_HOST, model=DEFAULT_OLLAMA_MODEL)
    calls: list[tuple[str, dict]] = []

    def fake_post_json(path: str, payload: dict) -> dict:
        calls.append((path, payload))
        return {
            "model": DEFAULT_OLLAMA_MODEL,
            "message": {"content": '{"alternatives": []}'},
        }

    monkeypatch.setattr(client, "_post_json", fake_post_json)

    response = client.complete(system="system prompt", user="user prompt")

    assert response.model == DEFAULT_OLLAMA_MODEL
    assert response.text == '{"alternatives": []}'
    assert calls == [
        (
            "/api/chat",
            {
                "model": DEFAULT_OLLAMA_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": "system prompt"},
                    {"role": "user", "content": "user prompt"},
                ],
            },
        )
    ]


def test_ollama_embed_falls_back_to_legacy_endpoint(
    monkeypatch: pytest.MonkeyPatch,
):
    client = OllamaClient(
        host=DEFAULT_OLLAMA_HOST,
        model=DEFAULT_OLLAMA_MODEL,
        embed_model="nomic-embed-text",
    )
    calls: list[tuple[str, dict]] = []

    def fake_post_json(path: str, payload: dict) -> dict:
        calls.append((path, payload))
        if path == "/api/embed":
            raise RuntimeError("unsupported endpoint")
        return {"embedding": [0.1, 0.2, 0.3]}

    monkeypatch.setattr(client, "_post_json", fake_post_json)

    assert client.embed("hello") == [0.1, 0.2, 0.3]
    assert calls == [
        (
            "/api/embed",
            {"model": "nomic-embed-text", "input": "hello"},
        ),
        (
            "/api/embeddings",
            {"model": "nomic-embed-text", "prompt": "hello"},
        ),
    ]
