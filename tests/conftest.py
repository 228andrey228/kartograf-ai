"""Тесты не обращаются к настоящей модели: HTTP провайдера подменяется."""

import json

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from app.config import Settings
from app.llm import LLMClient
from app.main import app, get_llm

SOURCE = (
    "Дрель ударная VoltMaster VM-850, артикул VM850-01. "
    "Мощность 850 Вт. Масса 2,4 кг. В комплекте: кейс, боковая рукоятка."
)

CARD = {
    "name": "Дрель ударная VoltMaster VM-850",
    "sku": "VM850-01",
    "brand": "VoltMaster",
    "model": "VM-850",
    "category": "Электроинструмент / Дрели",
    "description": "Ударная дрель мощностью 850 Вт.",
    "characteristics": [
        {"name": "Мощность", "value": "850", "unit": "Вт", "source_quote": "Мощность 850 Вт"},
        {"name": "Масса", "value": "2.4", "unit": "кг", "source_quote": "Масса 2,4 кг"},
    ],
    "package_contents": ["кейс", "боковая рукоятка"],
}


def completion(content, finish_reason="stop", refusal=None):
    if isinstance(content, dict):
        content = json.dumps(content, ensure_ascii=False)
    return httpx2.Response(
        200,
        json={
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content, "refusal": refusal},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


class FakeProvider:
    def __init__(self):
        self.replies = []
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append(body)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture
def make_client(provider):
    def factory(**overrides):
        settings = Settings(_env_file=None, llm_model="test-model", **overrides)
        openai_client = AsyncOpenAI(
            base_url="http://llm.test/v1",
            api_key="test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(provider)),
        )
        llm = LLMClient(openai_client, settings)
        app.dependency_overrides[get_llm] = lambda: llm
        return TestClient(app)

    yield factory
    app.dependency_overrides.clear()


@pytest.fixture
def client(make_client):
    return make_client()
