import copy

import pytest

from app.review import contains, review_card
from app.schemas import ProductCard
from tests.conftest import CARD, SOURCE


@pytest.mark.parametrize(
    ("haystack", "needle", "expected"),
    [
        ("Мощность 850 Вт", "850", True),
        ("Мощность 850Вт", "850", True),
        ("Мощность 850Вт", "Вт", True),
        ("Мощность 850 Вт", "85", False),
        ("Масса 2,4 кг", "2.4", True),
        ("Масса 2,4 кг", "4", False),
        ("Масса 2,4 кг", "2", False),
        ("Напряжение 220 В", "Вт", False),
        ("Артикул VM850-01.", "VM850-01", True),
        ("Артикул VM850-012", "VM850-01", False),
    ],
)
def test_contains(haystack, needle, expected):
    assert contains(haystack, needle) is expected


def codes(change):
    data = copy.deepcopy(CARD)
    change(data)
    return [issue.code for issue in review_card(ProductCard.model_validate(data), SOURCE).issues]


def test_correct_card_has_no_issues():
    assert codes(lambda card: None) == []


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda c: c.update(sku="XX-999"), "not_in_source"),
        (lambda c: c["characteristics"][0].update(value="900"), "value_not_in_quote"),
        (lambda c: c["characteristics"][0].update(unit="кВт"), "unit_not_in_quote"),
        (
            lambda c: c["characteristics"][0].update(source_quote="Мощность 900 Вт"),
            "quote_not_in_source",
        ),
        (lambda c: c.update(description="Гарантия 5 лет."), "unknown_number"),
    ],
)
def test_hallucinations_are_flagged(change, code):
    assert codes(change) == [code]


def test_missing_fields_are_computed_by_code():
    data = {**CARD, "sku": "не указано", "characteristics": []}

    review = review_card(ProductCard.model_validate(data), SOURCE)

    assert review.missing_fields == ["sku", "characteristics"]
    assert review.is_complete is False
