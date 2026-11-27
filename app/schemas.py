"""Контракты данных.

Модели с префиксом базового класса LLMOutput описывают то, что обязана вернуть
модель. Из них строится JSON Schema, и ими же проверяется ответ.
"""

from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

MAX_SOURCE_CHARS = 12_000

EMPTY_MARKERS = {"", "null", "none", "нет данных", "не указано"}


def _not_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("строка не должна быть пустой")
    return value


def _blank_to_none(value: object) -> object:
    if isinstance(value, str):
        value = value.strip()
        if value.casefold() in EMPTY_MARKERS:
            return None
    return value


# Ограничения заданы валидаторами, а не minLength: так JSON Schema остаётся простой
# и принимается разными провайдерами в строгом режиме.
RequiredText = Annotated[str, AfterValidator(_not_blank)]
OptionalText = Annotated[str | None, BeforeValidator(_blank_to_none)]


class LLMOutput(BaseModel):
    # Строгий режим требует additionalProperties=false и все поля в required,
    # поэтому у полей нет значений по умолчанию.
    model_config = ConfigDict(extra="forbid")


# ---------- Что возвращает модель ----------


class Characteristic(LLMOutput):
    name: RequiredText = Field(description="Название характеристики, например «Мощность»")
    value: RequiredText = Field(description="Значение без единицы измерения")
    unit: OptionalText = Field(description="Единица измерения (Вт, мм, кг) или null")
    source_quote: RequiredText = Field(
        description="Дословный фрагмент источника, из которого взято значение"
    )


class ProductCard(LLMOutput):
    name: OptionalText = Field(description="Название товара для витрины")
    sku: OptionalText = Field(description="Артикул строго как в источнике или null")
    brand: OptionalText = Field(description="Бренд или null")
    model: OptionalText = Field(description="Модель или null")
    category: OptionalText = Field(description="Предлагаемая категория каталога")
    description: OptionalText = Field(description="Нейтральное описание из 2-4 предложений")
    characteristics: list[Characteristic]
    package_contents: list[str] = Field(description="Комплектация из источника")

    @field_validator("characteristics")
    @classmethod
    def unique_names(cls, items: list[Characteristic]) -> list[Characteristic]:
        names = [item.name.casefold() for item in items]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"названия характеристик повторяются: {', '.join(duplicates)}")
        return items


class Description(LLMOutput):
    title: RequiredText = Field(description="Заголовок карточки")
    description: RequiredText = Field(description="Текст описания")
    highlights: list[RequiredText] = Field(description="3-5 коротких преимуществ из фактов")


# ---------- Запросы и ответы API ----------


class GenerationParams(BaseModel):
    temperature: float | None = Field(
        None, ge=0.0, le=2.0, description="Если не задана, берётся значение эндпоинта"
    )
    seed: int | None = Field(None, description="Зерно для повторяемости (если поддерживается)")


class DraftRequest(GenerationParams):
    source_text: str = Field(min_length=20, max_length=MAX_SOURCE_CHARS)
    category_hint: str | None = Field(None, max_length=200)

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "source_text": "Дрель ударная VoltMaster VM-850, артикул VM850-01. "
                    "Мощность 850 Вт. Масса 2,4 кг. В комплекте: кейс, боковая рукоятка.",
                    "temperature": 0.1,
                }
            ]
        }
    )


class DescriptionRequest(GenerationParams):
    product_name: str = Field(min_length=2, max_length=300)
    facts: list[Annotated[str, StringConstraints(min_length=1, max_length=500)]] = Field(
        min_length=1, max_length=40
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "product_name": "Дрель ударная VoltMaster VM-850",
                    "facts": ["Мощность 850 Вт", "Масса 2,4 кг", "Кейс в комплекте"],
                    "temperature": 0.7,
                }
            ]
        }
    )


class GenerationMeta(BaseModel):
    model: str
    temperature: float
    seed: int | None
    structured_mode: str
    attempts: int
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int


class Issue(BaseModel):
    field: str
    code: str
    message: str


class Review(BaseModel):
    """Автоматические проверки кодом. Решение всё равно принимает менеджер."""

    missing_fields: list[str]
    issues: list[Issue]
    is_complete: bool


class DraftResponse(BaseModel):
    card: ProductCard
    review: Review
    meta: GenerationMeta


class DescriptionResponse(BaseModel):
    result: Description
    review: Review
    meta: GenerationMeta
