# GrammarlyAI — проверка домашних заданий по русскому языку
# Flask + GigaChat + RAG (векторный поиск правил)

import os
import re
import json
import uuid
import requests
import urllib3
import chromadb
from sentence_transformers import SentenceTransformer

from flask import Flask, render_template, request
from dotenv import load_dotenv

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY")

app = Flask(__name__)

# --- RAG: загрузка модели и векторной базы ---
embed_model = SentenceTransformer("cointegrated/rubert-tiny2")
chroma_client = chromadb.PersistentClient(path="./rules_db")
rules_collection = chroma_client.get_or_create_collection(name="russian_rules")


def find_relevant_rules(text, k=3):
    """Ищет k наиболее близких по смыслу правил в базе."""
    query_emb = embed_model.encode(text).tolist()
    results = rules_collection.query(
        query_embeddings=[query_emb],
        n_results=k,
    )
    return results["documents"][0]


if not AUTH_KEY:
    print("!!! ВНИМАНИЕ: не задан GIGACHAT_AUTH_KEY в .env")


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
    r.raise_for_status()
    return r.json()["access_token"]


def ask_gigachat(token, system_prompt, user_prompt):
    """Универсальный запрос к GigaChat."""
    url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "GigaChat-2-Max",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.05,
    }
    r = requests.post(url, headers=headers, json=body, verify=False, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def extract_json(answer):
    """Пытается вытащить JSON из ответа модели."""
    clean = answer.strip().replace("```json", "").replace("```", "").strip()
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


BAD_COMMENTS = [
    "неправильное написание",
    "неверная буква",
    "ошибочное написание",
    "ошибка в слове",
    "ошибка",
    "нужно исправить",
    "исправлено ии",
]


def fix_comment(word, correct, comment, err_type):
    """Защита от тупых комментариев: если ИИ написал отписку — заменяем на правило."""
    c = comment.lower().strip()
    w = word.lower()
    corr = correct.lower()
    t = err_type.lower()
    is_bad = (not c) or any(bad in c for bad in BAD_COMMENTS)
    if not is_bad:
        return comment

    if "пунктуац" in t:
        if "," in correct or "—" in correct or ":" in correct:
            return "нужен знак препинания по правилам пунктуации"
        return "пунктуационная ошибка"
    if "не " in corr and not w.startswith("не "):
        return "«не» с глаголами пишется раздельно"
    if any(s in w for s in "чщ") and ("у" in corr or "ю" in w):
        return "ЧУ-ЩУ пишется с буквой У"
    if any(s in w for s in "жш"):
        return "правописание после шипящих"
    return "проверь написание по правилу или словарю"


def normalize_errors(errors):
    """Убирает дубли и чинит пустые/тупые комментарии."""
    seen = set()
    clean = []
    for e in errors:
        if not isinstance(e, dict):
            continue
        word = str(e.get("word", "")).strip()
        correct = str(e.get("correct", "")).strip()
        err_type = str(e.get("type", "ошибка")).strip()
        comment = str(e.get("comment", "")).strip()
        if not word or not correct:
            continue
        key = (word.lower(), correct.lower())
        if key in seen:
            continue
        seen.add(key)
        if not comment:
            comment = fix_comment(word, correct, "", err_type)
        else:
            comment = fix_comment(word, correct, comment, err_type)
        clean.append({
            "word": word,
            "correct": correct,
            "type": err_type,
            "comment": comment,
        })
    return clean


def check_spelling(token, text):
    """Первый запрос: орфография и грамматика с опорой на найденные правила."""
    relevant_rules = find_relevant_rules(text)
    rules_block = "\n".join(f"- {r}" for r in relevant_rules)

    system_prompt = (
        "Ты строгий учитель русского языка. Проверь орфографию и грамматику текста.\n"
        "ОБЯЗАТЕЛЬНО опирайся на эти правила:\n"
        f"{rules_block}\n\n"
        "ПРАВИЛА ОТВЕТА:\n"
        "1. Исправляй слова по смыслу предложения.\n"
        "2. Пунктуацию НЕ проверяй на этом шаге, только слова.\n"
        "3. Для КАЖДОЙ ошибки заполни: word, correct, type, comment.\n"
        "4. type: строго 'орфография' или 'грамматика'.\n"
        "5. comment: конкретное школьное правило (2–6 слов). ЗАПРЕЩЕНЫ общие фразы.\n"
        "6. grade: строка от '2' до '5'.\n"
        "7. corrected_text: весь текст с исправленными словами, но без добавленных запятых.\n"
        "Ответ — ТОЛЬКО валидный JSON без markdown:\n"
        '{"errors": [{"word": "...", "correct": "...", "type": "...", "comment": "..."}], '
        '"grade": "2", "summary": "...", "corrected_text": "..."}'
    )
    answer = ask_gigachat(token, system_prompt, "Текст ученика:\n" + text)
    data = extract_json(answer) or {}
    return {
        "errors": data.get("errors", []),
        "grade": data.get("grade", "?"),
        "summary": data.get("summary", "Не удалось разобрать ответ ИИ"),
        "corrected_text": data.get("corrected_text", ""),
    }


def check_punctuation(token, text):
    """Второй запрос: только пунктуация по уже исправленному тексту."""
    relevant_rules = find_relevant_rules(text, k=2)
    rules_block = "\n".join(f"- {r}" for r in relevant_rules)

    system_prompt = (
        "Ты учитель русского языка. Проверь ТОЛЬКО пунктуацию в тексте.\n"
        "Текст уже проверен на орфографию, слова в нём правильные.\n"
        "ОБЯЗАТЕЛЬНО опирайся на эти правила:\n"
        f"{rules_block}\n\n"
        "Найди, где не хватает запятых или других знаков.\n"
        "Для каждой ошибки заполни: word, correct, type ('пунктуация'), comment.\n"
        "ЗАПРЕЩЕНЫ отписки: 'ошибка', 'нужно исправить'.\n"
        "Также верни final_text — весь текст с правильными словами И знаками.\n"
        "Ответ — ТОЛЬКО валидный JSON:\n"
        '{"errors": [{"word": "...", "correct": "...", "type": "пунктуация", "comment": "..."}], '
        '"final_text": "..."}'
    )
    answer = ask_gigachat(token, system_prompt, "Текст ученика:\n" + text)
    data = extract_json(answer) or {}
    return {
        "errors": data.get("errors", []),
        "final_text": data.get("final_text", ""),
    }


def parse_text_fallback(answer):
    """Запасной вариант, если JSON вообще не пришёл."""
    errors = []
    pattern = re.compile(r"«([^»]+)»\s*→\s*(?:правильно\s*)?«([^»]+)»")
    for m in pattern.finditer(answer):
        errors.append({
            "word": m.group(1),
            "correct": m.group(2),
            "type": "орфография",
            "comment": "проверь по правилу",
        })
    grade_match = re.search(r"[Оо]ценка[:\s]*([2-5])", answer)
    grade = grade_match.group(1) if grade_match else "?"
    return {
        "errors": errors,
        "grade": grade,
        "summary": "Проверка выполнена (текстовый разбор)",
        "corrected_text": "",
    }


def check_text(text):
    """Два запроса к GigaChat: орфография -> пунктуация. Возвращает всё вместе."""
    token = get_token()
    spelling = check_spelling(token, text)
    corrected = spelling.get("corrected_text") or text
    punct = check_punctuation(token, corrected)
    all_errors = spelling.get("errors", []) + punct.get("errors", [])
    clean_errors = normalize_errors(all_errors)
    final_text = punct.get("final_text") or corrected
    return {
        "errors": clean_errors,
        "grade": str(spelling.get("grade", "?")),
        "summary": spelling.get("summary", "") or "Проверка выполнена",
        "corrected_text": final_text,
    }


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