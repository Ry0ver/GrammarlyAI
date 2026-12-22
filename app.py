# GrammarlyAI — проверка домашних заданий по русскому языку
# Flask + GigaChat

import os
import re
import json
import uuid
import requests
import urllib3
from flask import Flask, render_template, request
from dotenv import load_dotenv

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY")

app = Flask(__name__)


if not AUTH_KEY:
    print("!!! ВНИМАНИЕ: не задан GIGACHAT_AUTH_KEY в .env")
    print("!!! Проверка работать не будет, пока не впишешь ключ")


def keys_ok():
    return bool(AUTH_KEY)


def get_token():
    """Получаем токен доступа у GigaChat."""
    url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "RqUID": str(uuid.uuid4()),
        "Authorization": f"Basic {AUTH_KEY}",
    }
    data = {"scope": "GIGACHAT_API_PERS"}
    r = requests.post(url, headers=headers, data=data, verify=False, timeout=30)
    if r.status_code != 200:
        print("Ответ GigaChat при ошибке токена:", r.status_code, r.text)
    r.raise_for_status()
    return r.json()["access_token"]


def extract_json(answer):
    """Пытается вытащить JSON из ответа модели, даже если он обёрнут в текст."""
    clean = answer.strip()
    clean = clean.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    start = clean.find("{")
    end = clean.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(clean[start:end + 1])
        except json.JSONDecodeError:
            pass

    return None


def parse_text_fallback(answer):
    """Запасной вариант: парсим текстовый ответ модели вручную."""
    errors = []

    pattern = re.compile(r"«([^»]+)»\s*→\s*(?:правильно\s*)?«([^»]+)»")
    for m in pattern.finditer(answer):
        errors.append({
            "word": m.group(1),
            "correct": m.group(2),
            "type": "ошибка",
            "comment": "исправлено ИИ",
        })

    grade_match = re.search(r"[Оо]ценка[:\s]*([2-5])", answer)
    grade = grade_match.group(1) if grade_match else "?"

    return {
        "errors": errors,
        "grade": grade,
        "summary": "Проверка выполнена (текстовый разбор)",
    }


def normalize_result(result):
    """Приводит ответ ИИ к единому виду: все поля на месте, комментарии не пустые."""
    if not isinstance(result, dict):
        return {"errors": [], "grade": "?", "summary": "Некорректный ответ ИИ"}

    errors = result.get("errors") or []
    clean_errors = []

    for e in errors:
        if not isinstance(e, dict):
            continue

        word = e.get("word", "")
        correct = e.get("correct", "")
        err_type = e.get("type", "ошибка")
        comment = (e.get("comment") or "").strip()

        if not comment:
            if "орфограф" in err_type.lower():
                comment = "орфографическая ошибка"
            elif "пунктуац" in err_type.lower():
                comment = "пунктуационная ошибка"
            elif "граммат" in err_type.lower():
                comment = "грамматическая ошибка"
            else:
                comment = "нужно исправить"

        clean_errors.append({
            "word": word,
            "correct": correct,
            "type": err_type,
            "comment": comment,
        })

    return {
        "errors": clean_errors,
        "grade": str(result.get("grade", "?")),
        "summary": result.get("summary", "") or "Проверка выполнена",
    }


def check_text(text):
    """Отправляет текст в GigaChat и возвращает разобранный результат."""

    token = get_token()
    url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    # Системная инструкция: правила, примеры и строгий формат
    system_prompt = (
        "Ты учитель русского языка. Проверяй работы учеников строго и по смыслу.\n\n"
        "ПРАВИЛА ПРОВЕРКИ:\n"
        "1. Не заменяй слова на другие по смыслу. Исправляй именно то, что хотел написать ученик "
        "с учётом всего предложения. Например, 'низнау' в контексте 'бегу, не знаю' — это 'не знаю' "
        "(слитное написание частицы 'не' с глаголом), а НЕ 'низко'.\n"
        "2. Обязательно проверяй слитное и раздельное написание (например: 'не знаю' пишется раздельно).\n"
        "3. Обязательно проверяй пунктуацию: даже если в тексте вообще нет знаков препинания, "
        "ищи места, где должны стоять запятые (повторяющиеся слова, обращения, союзные слова 'чего', 'что', 'который', сложные предложения).\n"
        "4. Для КАЖДОЙ ошибки заполняй все 4 поля: word, correct, type, comment.\n"
        "5. type — строго одно из: орфография, пунктуация, грамматика.\n"
        "6. comment — краткое объяснение (2–6 слов), почему так пишется/ставится знак.\n"
        "7. grade — строка от '2' до '5'.\n\n"
        "ОТВЕЧАЙ ТОЛЬКО ВАЛИДНЫМ JSON без markdown, без ```json и без текста вокруг.\n"
        "Пример структуры ответа:\n"
        "{\n"
        '  "errors": [\n'
        '    {"word": "карова", "correct": "корова", "type": "орфография", "comment": "словарное слово, безударная о"},\n'
        '    {"word": "Я купил хлеб молоко", "correct": "Я купил хлеб, молоко", "type": "пунктуация", "comment": "запятая между однородными дополнениями"}\n'
        "  ],\n"
        '  "grade": "3",\n'
        '  "summary": "Есть орфографические и пунктуационные ошибки"\n'
        "}\n"
        "Если ошибок правда нет — верни пустой массив errors."
    )

    body = {
        "model": "GigaChat-2-Max",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Проверь текст ученика:\n" + text},
        ],
        "temperature": 0.01,
    }

    r = requests.post(url, headers=headers, json=body, verify=False, timeout=60)
    if r.status_code != 200:
        print("Ошибка GigaChat:", r.status_code, r.text)
        r.raise_for_status()

    answer = r.json()["choices"][0]["message"]["content"]
    print("СЫРОЙ ОТВЕТ МОДЕЛИ:", repr(answer[:500]))

    result = extract_json(answer)
    if result:
        return normalize_result(result)

    print("JSON не найден, парсим текст...")
    return normalize_result(parse_text_fallback(answer))


@app.route("/")
def index():
    return render_template("index.html", keys_missing=not keys_ok())


@app.route("/check", methods=["POST"])
def check():
    if not keys_ok():
        return render_template(
            "index.html",
            error="Не задан GIGACHAT_AUTH_KEY. Проверь .env",
            keys_missing=True,
        )

    text = request.form.get("text", "").strip()
    if not text:
        return render_template("index.html", error="Введите текст работы", keys_missing=False)

    try:
        result = check_text(text)
    except Exception as e:
        return render_template(
            "index.html",
            error=f"Ошибка при обращении к GigaChat: {e}",
            keys_missing=False,
        )

    return render_template("result.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)