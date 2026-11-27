"""Сценарии приложения: промпт -> LLM -> проверки."""

from pathlib import Path

from app.llm import LLMClient
from app.review import review_card, review_description
from app.schemas import (
    Description,
    DescriptionRequest,
    DescriptionResponse,
    DraftRequest,
    DraftResponse,
    ProductCard,
)

PROMPTS = Path(__file__).parent / "prompts"
EXTRACT_PROMPT = (PROMPTS / "extract_card.txt").read_text(encoding="utf-8")
DESCRIPTION_PROMPT = (PROMPTS / "write_description.txt").read_text(encoding="utf-8")

EXTRACT_TEMPERATURE = 0.1  # факты: минимум вариативности
DESCRIPTION_TEMPERATURE = 0.7  # текст: больше разнообразия


async def draft_card(request: DraftRequest, llm: LLMClient) -> DraftResponse:
    user = f"<source>\n{request.source_text}\n</source>"
    if request.category_hint:
        user = f"Подсказка по категории: {request.category_hint}\n\n{user}"
    temperature = EXTRACT_TEMPERATURE if request.temperature is None else request.temperature
    card, meta = await llm.generate(
        ProductCard,
        system=EXTRACT_PROMPT,
        user=user,
        temperature=temperature,
        seed=request.seed,
    )
    return DraftResponse(card=card, review=review_card(card, request.source_text), meta=meta)


async def write_description(request: DescriptionRequest, llm: LLMClient) -> DescriptionResponse:
    facts = "\n".join(f"- {fact}" for fact in request.facts)
    temperature = DESCRIPTION_TEMPERATURE if request.temperature is None else request.temperature
    result, meta = await llm.generate(
        Description,
        system=DESCRIPTION_PROMPT,
        user=f"Товар: {request.product_name}\n<facts>\n{facts}\n</facts>",
        temperature=temperature,
        seed=request.seed,
    )
    source = f"{request.product_name}\n{facts}"
    return DescriptionResponse(result=result, review=review_description(result, source), meta=meta)
