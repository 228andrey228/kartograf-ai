"""Проверки без ИИ: чего не хватает и что не подтверждается источником.

Это эвристики. Они подсказывают менеджеру, куда смотреть, но не доказывают,
что остальное верно (например, могут не заметить значение, приписанное не той
характеристике).
"""

import re

from app.schemas import Description, Issue, ProductCard, Review

REQUIRED_FIELDS = ("name", "sku", "category", "description", "characteristics")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)  # 2,4 -> 2.4
    return " ".join(text.split())


def contains(haystack: str, needle: str) -> bool:
    """Есть ли needle в haystack как отдельный фрагмент: «80» не найдётся в «800»."""
    haystack, needle = normalize(haystack), normalize(needle)
    if not needle:
        return False
    left = right = ""
    if needle[0].isdigit():
        left = r"(?<!\d)(?<!\d\.)"
    elif needle[0].isalpha():
        left = r"(?<![^\W\d_])"
    if needle[-1].isdigit():
        right = r"(?!\.?\d)"
    elif needle[-1].isalpha():
        right = r"(?![^\W\d_])"
    return re.search(left + re.escape(needle) + right, haystack) is not None


def unknown_numbers(text: str, source: str) -> list[str]:
    known = set(NUMBER.findall(normalize(source)))
    return sorted(set(NUMBER.findall(normalize(text))) - known)


def review_card(card: ProductCard, source: str) -> Review:
    missing = [field for field in REQUIRED_FIELDS if not getattr(card, field)]
    issues: list[Issue] = []

    def add(field: str, code: str, message: str) -> None:
        issues.append(Issue(field=field, code=code, message=message))

    for field in ("sku", "brand", "model"):
        value = getattr(card, field)
        if value and not contains(source, value):
            add(field, "not_in_source", f"«{value}» не найдено в источнике")

    for index, item in enumerate(card.characteristics):
        path = f"characteristics[{index}]"
        if not contains(source, item.source_quote):
            add(path, "quote_not_in_source", f"{item.name}: цитаты нет в источнике")
        elif not contains(item.source_quote, item.value):
            add(path, "value_not_in_quote", f"{item.name}: значения «{item.value}» нет в цитате")
        elif item.unit and not contains(item.source_quote, item.unit):
            add(path, "unit_not_in_quote", f"{item.name}: проверьте единицу «{item.unit}»")

    for entry in card.package_contents:
        if not contains(source, entry):
            add("package_contents", "not_in_source", f"«{entry}»: проверьте по источнику")

    for field in ("name", "description"):
        numbers = unknown_numbers(getattr(card, field) or "", source)
        if numbers:
            add(field, "unknown_number", f"Чисел нет в источнике: {', '.join(numbers)}")

    return Review(missing_fields=missing, issues=issues, is_complete=not missing)


def review_description(result: Description, source: str) -> Review:
    text = " ".join([result.title, result.description, *result.highlights])
    numbers = unknown_numbers(text, source)
    issues = (
        [
            Issue(
                field="result",
                code="unknown_number",
                message=f"Чисел нет в фактах: {', '.join(numbers)}",
            )
        ]
        if numbers
        else []
    )
    return Review(missing_fields=[], issues=issues, is_complete=True)
