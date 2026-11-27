"""Клиент LLM: один OpenAI-совместимый интерфейс и структурированный вывод."""

import json
import logging
import time
from typing import Any, TypeVar

from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.errors import (
    LLMInvalidResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMTruncatedError,
    LLMUnavailableError,
)
from app.schemas import GenerationMeta

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self, client: AsyncOpenAI, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    @property
    def model(self) -> str:
        return self._settings.llm_model

    async def generate(
        self,
        schema: type[T],
        *,
        system: str,
        user: str,
        temperature: float,
        seed: int | None = None,
    ) -> tuple[T, GenerationMeta]:
        """Вернуть проверенный объект schema или выбросить AppError.

        Если ответ не прошёл проверку, модель получает текст ошибок и ещё одну
        попытку (LLM_REPAIR_ATTEMPTS). Сетевые сбои повторяет сам SDK.
        """
        settings = self._settings
        json_schema = schema.model_json_schema()

        if settings.llm_structured_mode == "json_object":
            system += (
                "\n\nВерни только JSON-объект, соответствующий этой JSON Schema:\n"
                + json.dumps(json_schema, ensure_ascii=False)
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        started = time.perf_counter()
        prompt_tokens = completion_tokens = 0
        errors = ""
        max_attempts = 1 + settings.llm_repair_attempts

        for attempt in range(1, max_attempts + 1):
            response = await self._call(messages, schema.__name__, json_schema, temperature, seed)
            if response.usage:
                prompt_tokens += response.usage.prompt_tokens
                completion_tokens += response.usage.completion_tokens

            if not response.choices:
                raise LLMInvalidResponseError("Провайдер вернул ответ без вариантов")
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise LLMTruncatedError(
                    "Ответ обрезан по лимиту токенов: увеличьте LLM_MAX_TOKENS или контекст"
                )
            if choice.message.refusal or choice.finish_reason == "content_filter":
                raise LLMRefusalError("Модель отказалась отвечать на этот запрос")

            raw = choice.message.content or ""
            try:
                result = schema.model_validate_json(raw)
            except ValidationError as exc:
                errors = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'ответ'}: {e['msg']}"
                    for e in exc.errors()[:10]
                )
                logger.warning("Невалидный ответ, попытка %d: %s", attempt, errors)
                messages = messages[:2] + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"Ответ не прошёл проверку: {errors}\n"
                        "Верни исправленный JSON строго по схеме, без пояснений.",
                    },
                ]
                continue

            meta = GenerationMeta(
                model=response.model or settings.llm_model,
                temperature=temperature,
                seed=seed,
                structured_mode=settings.llm_structured_mode,
                attempts=attempt,
                latency_ms=int((time.perf_counter() - started) * 1000),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            logger.info("Генерация %s: %s", schema.__name__, meta.model_dump_json())
            return result, meta

        raise LLMInvalidResponseError(
            f"Модель не вернула валидный JSON за {max_attempts} попыт.", details=errors
        )

    async def _call(
        self,
        messages: list[dict[str, str]],
        schema_name: str,
        json_schema: dict[str, Any],
        temperature: float,
        seed: int | None,
    ):
        settings = self._settings
        if settings.llm_structured_mode == "json_schema":
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
            }
        else:
            response_format = {"type": "json_object"}

        # Необязательные параметры отправляем, только если они заданы.
        extra_body: dict[str, Any] = {}
        if settings.llm_reasoning_effort:
            extra_body["reasoning_effort"] = settings.llm_reasoning_effort
        if settings.llm_require_parameters:
            # OpenRouter: выбирать только провайдеров, поддерживающих все параметры.
            extra_body["provider"] = {"require_parameters": True}
        if seed is not None:
            extra_body["seed"] = seed

        try:
            return await self._client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=temperature,
                max_tokens=settings.llm_max_tokens,
                response_format=response_format,
                extra_body=extra_body or None,
            )
        except APIConnectionError as exc:  # включает таймаут
            logger.error("LLM недоступна: %r", exc)
            raise LLMUnavailableError("Не удалось связаться с LLM или истёк таймаут") from exc
        except APIStatusError as exc:
            logger.error("LLM вернула %s: %s", exc.status_code, exc.message)
            if exc.status_code == 429 or exc.status_code >= 500:
                raise LLMUnavailableError(
                    f"LLM временно недоступна (HTTP {exc.status_code})"
                ) from exc
            raise LLMRequestError(
                f"LLM отклонила запрос (HTTP {exc.status_code}): проверьте ключ, "
                "название модели и поддержку параметров. Подробности в логе."
            ) from exc

    async def is_model_available(self) -> bool:
        try:
            models = await self._client.with_options(timeout=10, max_retries=0).models.list()
        except (APIConnectionError, APIStatusError) as exc:
            logger.warning("Проверка LLM не прошла: %r", exc)
            return False
        wanted = self._settings.llm_model
        # Ollama добавляет к имени тег :latest.
        return any(m.id in {wanted, f"{wanted}:latest"} for m in models.data)
