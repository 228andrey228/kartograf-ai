"""Ошибки приложения. Каждая знает свой HTTP-статус и машинный код."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"
    headers: dict[str, str] | None = None

    def __init__(self, message: str, details: object = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class LLMUnavailableError(AppError):
    status_code = 503
    code = "llm_unavailable"
    headers = {"Retry-After": "30"}


class LLMRequestError(AppError):
    """Провайдер отклонил запрос: неверный ключ, модель или параметр."""

    status_code = 502
    code = "llm_request_failed"


class LLMInvalidResponseError(AppError):
    status_code = 502
    code = "llm_invalid_response"


class LLMTruncatedError(AppError):
    status_code = 502
    code = "llm_response_truncated"


class LLMRefusalError(AppError):
    status_code = 422
    code = "llm_refusal"
