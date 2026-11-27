"""Демонстрация на запущенном сервере: черновик и сравнение температур.

Запуск (во втором терминале): python scripts/demo.py
"""

import json
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "drill.txt"
RUNS = 3


def post(path: str, body: dict) -> dict:
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}: {exc.read().decode()}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Сервер не отвечает ({exc.reason}). Запустите uvicorn.") from exc


def main() -> None:
    print("=== 1. Черновик карточки ===")
    draft = post("/api/v1/cards/draft", {"source_text": EXAMPLE.read_text(encoding="utf-8")})
    print(json.dumps(draft, ensure_ascii=False, indent=2))

    facts = ["Мощность 850 Вт", "Масса 2,4 кг", "Есть реверс", "Кейс в комплекте"]
    for temperature in (0.0, 1.2):
        print(f"\n=== 2. Описание, temperature={temperature}, запусков: {RUNS} ===")
        texts = []
        for number in range(1, RUNS + 1):
            answer = post(
                "/api/v1/descriptions",
                {
                    "product_name": "Дрель VoltMaster VM-850",
                    "facts": facts,
                    "temperature": temperature,
                },
            )
            texts.append(answer["result"]["description"])
            print(f"[{number}] {texts[-1]}")
        print(f"Разных вариантов: {len(set(texts))} из {RUNS}")


if __name__ == "__main__":
    main()
