import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI

from app.config import get_settings
from app.errors import AppError
from app.llm import LLMClient
from app.schemas import DescriptionRequest, DescriptionResponse, DraftRequest, DraftResponse
from app.service import draft_card, write_description

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    async with AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=settings.llm_timeout_seconds,
        max_retries=1,
    ) as client:
        app.state.llm = LLMClient(client, settings)
        yield


app = FastAPI(
    title="Kartograf AI",
    summary="ИИ-черновики карточек товаров с проверкой по источнику",
    version="0.1.0",
    lifespan=lifespan,
)


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm


LLM = Annotated[LLMClient, Depends(get_llm)]


def error_response(status: int, code: str, message: str, details: object = None, headers=None):
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details}},
        headers=headers,
    )


@app.exception_handler(AppError)
async def handle_app_error(_: Request, exc: AppError):
    return error_response(exc.status_code, exc.code, exc.message, exc.details, exc.headers)


@app.exception_handler(Exception)
async def handle_unexpected_error(_: Request, exc: Exception):
    logger.error("Непредвиденная ошибка", exc_info=exc)
    return error_response(500, "internal_error", "Внутренняя ошибка сервиса")


@app.exception_handler(RequestValidationError)
async def handle_validation_error(_: Request, exc: RequestValidationError):
    details = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
    return error_response(422, "validation_error", "Некорректный запрос", details)


@app.get("/health", tags=["service"])
async def health():
    """Жив ли сам сервис (LLM не вызывается)."""
    return {"status": "ok"}


@app.get("/health/llm", tags=["service"])
async def health_llm(llm: LLM):
    """Доступен ли провайдер и есть ли у него выбранная модель."""
    if await llm.is_model_available():
        return {"status": "ok", "model": llm.model}
    return error_response(503, "llm_unavailable", "LLM недоступна или модель не найдена")


@app.post("/api/v1/cards/draft", response_model=DraftResponse, tags=["ai"])
async def create_draft(body: DraftRequest, llm: LLM):
    """Текст производителя -> структурированный черновик карточки."""
    return await draft_card(body, llm)


@app.post("/api/v1/descriptions", response_model=DescriptionResponse, tags=["ai"])
async def create_description(body: DescriptionRequest, llm: LLM):
    """Список фактов -> описание товара."""
    return await write_description(body, llm)
