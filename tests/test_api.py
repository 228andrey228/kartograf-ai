import copy

import httpx2
import pytest

from tests.conftest import CARD, SOURCE, completion

DRAFT_URL = "/api/v1/cards/draft"


def draft(client, **extra):
    return client.post(DRAFT_URL, json={"source_text": SOURCE, **extra})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_draft_returns_structured_card(client, provider):
    provider.replies = [completion(CARD)]

    response = draft(client)

    assert response.status_code == 200
    body = response.json()
    assert body["card"]["sku"] == "VM850-01"
    assert body["review"] == {"missing_fields": [], "issues": [], "is_complete": True}
    assert body["meta"]["attempts"] == 1
    assert body["meta"]["temperature"] == 0.1


def test_request_to_provider_contains_strict_schema(client, provider):
    provider.replies = [completion(CARD)]

    draft(client)

    sent = provider.requests[0]
    response_format = sent["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    for obj in [schema, *schema["$defs"].values()]:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert "reasoning_effort" not in sent and "provider" not in sent


@pytest.mark.parametrize("temperature", [0.0, 0.7, 2.0])
def test_temperature_is_passed_to_provider(client, provider, temperature):
    provider.replies = [completion(CARD)]

    response = draft(client, temperature=temperature)

    assert provider.requests[0]["temperature"] == temperature
    assert response.json()["meta"]["temperature"] == temperature


def test_description_uses_higher_default_temperature(client, provider):
    provider.replies = [
        completion({"title": "Дрель", "description": "Мощность 900 Вт.", "highlights": ["Кейс"]})
    ]

    response = client.post(
        "/api/v1/descriptions", json={"product_name": "Дрель", "facts": ["Мощность 850 Вт"]}
    )

    assert provider.requests[0]["temperature"] == 0.7
    assert response.json()["review"]["issues"][0]["code"] == "unknown_number"


def test_optional_provider_parameters(make_client, provider):
    client = make_client(llm_reasoning_effort="none", llm_require_parameters=True)
    provider.replies = [completion(CARD)]

    draft(client, seed=42)

    sent = provider.requests[0]
    assert sent["reasoning_effort"] == "none"
    assert sent["provider"] == {"require_parameters": True}
    assert sent["seed"] == 42


def test_json_object_mode_puts_schema_into_prompt(make_client, provider):
    client = make_client(llm_structured_mode="json_object")
    provider.replies = [completion(CARD)]

    assert draft(client).status_code == 200

    sent = provider.requests[0]
    assert sent["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in sent["messages"][0]["content"]


@pytest.mark.parametrize("broken", ["это не JSON", '{"name": "Дрель"}', "", None])
def test_invalid_answer_is_repaired(client, provider, broken):
    provider.replies = [completion(broken), completion(CARD)]

    response = draft(client)

    assert response.status_code == 200
    assert response.json()["meta"]["attempts"] == 2
    assert response.json()["meta"]["prompt_tokens"] == 20
    repair = provider.requests[1]["messages"]
    assert [m["role"] for m in repair] == ["system", "user", "assistant", "user"]
    assert "не прошёл проверку" in repair[-1]["content"]


def test_duplicate_characteristics_are_rejected(client, provider):
    bad = copy.deepcopy(CARD)
    bad["characteristics"].append(bad["characteristics"][0])
    provider.replies = [completion(bad), completion(bad)]

    response = draft(client)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_invalid_response"
    assert "повторяются" in response.json()["error"]["details"]


@pytest.mark.parametrize(
    ("reply", "status", "code"),
    [
        (completion('{"na', finish_reason="length"), 502, "llm_response_truncated"),
        (completion(None, refusal="Не могу"), 422, "llm_refusal"),
        (httpx2.Response(401, json={"error": {"message": "bad key"}}), 502, "llm_request_failed"),
        (httpx2.Response(429, json={"error": {"message": "slow"}}), 503, "llm_unavailable"),
        (httpx2.Response(500, json={"error": {"message": "boom"}}), 503, "llm_unavailable"),
        (httpx2.ConnectError("refused"), 503, "llm_unavailable"),
        (httpx2.ReadTimeout("slow"), 503, "llm_unavailable"),
    ],
)
def test_provider_failures(client, provider, reply, status, code):
    provider.replies = [reply]

    response = draft(client)

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    if status == 503:
        assert response.headers["Retry-After"] == "30"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"source_text": "коротко"},
        {"source_text": SOURCE, "temperature": 2.5},
        {"source_text": SOURCE, "temperature": -0.1},
        {"source_text": "x" * 12_001},
    ],
)
def test_bad_request_never_reaches_llm(client, provider, body):
    response = client.post(DRAFT_URL, json=body)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert provider.requests == []


@pytest.mark.parametrize(
    ("model_id", "status"), [("test-model", 200), ("test-model:latest", 200), ("other", 503)]
)
def test_llm_health(client, provider, model_id, status):
    provider.replies = [
        httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": model_id, "object": "model", "created": 0, "owned_by": "x"}],
            },
        )
    ]

    assert client.get("/health/llm").status_code == status


def test_blank_markers_become_null(client, provider):
    card = copy.deepcopy(CARD)
    card["sku"] = "не указано"
    card["characteristics"][0]["unit"] = ""
    provider.replies = [completion(card)]

    body = draft(client).json()

    assert body["card"]["sku"] is None
    assert body["card"]["characteristics"][0]["unit"] is None
    assert body["review"]["missing_fields"] == ["sku"]
