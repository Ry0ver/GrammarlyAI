# GrammarlyAI — проверка домашних заданий по русскому языку
# Flask + GigaChat + RAG (векторный поиск правил)

import os
import re
import json
import uuid
import logging
import requests
import urllib3
import chromadb
import transformers
from sentence_transformers import SentenceTransformer

from flask import Flask, render_template, request
from dotenv import load_dotenv

# Убираем лишний шум из терминала
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
transformers.logging.set_verbosity_error()
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

load_dotenv()

AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY")

app = Flask(__name__)

# --- RAG: загрузка модели (оффлайн) и векторной базы ---
embed_model = SentenceTransformer("cointegrated/rubert-tiny2", local_files_only=True)
chroma_client = chromadb.PersistentClient(path="./rules_db")
rules_collection = chroma_client.get_or_create_collection(name="russian_rules")


def find_relevant_rules(text, category, k=2):
    """Ищет k правил строго из нужной категории (орфография / пунктуация)."""
    query_emb = embed_model.encode(text).tolist()
    results = rules_collection.query(
        query_embeddings=[query_emb],
        n_results=k,
        where={"category": category},
    )
    docs = results.get("documents") or [[]]
    return docs[0]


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
    """Защита от тупых и неправильных комментариев."""
    c = comment.lower().strip()
    w = word.lower()
    corr = correct.lower()
    t = err_type.lower()

    # Если ИИ приписал правило ЧУ-ЩУ, проверяем: реально ли менялась буква У/Ю?
    if "чу" in c or "щу" in c or "шипящ" in c:
        u_changed = ("у" in w) != ("у" in corr)
        yu_changed = ("ю" in w) != ("ю" in corr)
        if not (u_changed or yu_changed):
            return "безударная гласная в корне (проверь ударением)"

    is_bad = (not c) or any(bad in c for bad in BAD_COMMENTS)
    if not is_bad:
        return comment

    if "пунктуац" in t:
        return "нужен знак препинания по правилам пунктуации"
    if "не " in corr and not w.startswith("не "):
        return "«не» с глаголами пишется раздельно"
    if any(s in w for s in "чщ") and ("у" in corr or "ю" in w):
        return "ЧУ-ЩУ пишется с буквой У"
    if any(s in w for s in "жш"):
        return "правописание после шипящих"
    return "проверь написание по правилу или словарю"


def normalize_errors(errors):
    """Убирает дубли, мусорные правки и чинит комментарии."""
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

        # Убираем пробел перед знаками препинания в correct (например, " , чего" -> ", чего")
        correct = re.sub(r"\s+([,.:;!?])", r"\1", correct)

        # Для пунктуации: отбрасываем мусорные правки вроде "не" -> "не " или без знаков
        if "пунктуац" in err_type.lower():
            if word.lower() == correct.lower():
                continue
            if not re.search(r"[,.:;!?—\-]", correct):
                continue

        key = (word.lower(), correct.lower())
        if key in seen:
            continue
        seen.add(key)

        comment = fix_comment(word, correct, comment, err_type)

        clean.append({
            "word": word,
            "correct": correct,
            "type": err_type,
            "comment": comment,
        })
    return clean


def apply_corrections(text, errors):
    """Применяет исправления ко ВСЕМ вхождениям слова и убирает лишние пробелы."""
    result = text
    for e in errors:
        w = e["word"].strip()
        c = e["correct"].strip()
        if not w or not c or w.lower() == c.lower():
            continue

        # Убираем пробел перед знаками препинания в замене
        c = re.sub(r"\s+([,.:;!?])", r"\1", c)

        # Если замена начинается со знака препинания — съедаем пробел перед словом в тексте
        if c and c[0] in ",.:;!?":
            pattern = re.compile(r"\s*" + re.escape(w), re.IGNORECASE)

            def repl(m):
                return c
        else:
            pattern = re.compile(re.escape(w), re.IGNORECASE)

            def repl(m):
                orig = m.group(0)
                if orig and orig[0].isupper():
                    return c[0].upper() + c[1:] if c else c
                return c

        # Заменяем ВСЕ вхождения, а не только первое
        result = pattern.sub(repl, result)

    # Финальная чистка пробелов перед знаками препинания и двойных пробелов
    result = re.sub(r"\s+([,.:;!?])", r"\1", result)
    result = re.sub(r"\s{2,}", " ", result)
    return result


def check_spelling(token, text):
    """Первый запрос: орфография и грамматика с опорой на правила категории 'орфография'."""
    relevant_rules = find_relevant_rules(text, "орфография", k=3)
    rules_block = "\n".join(f"- {r}" for r in relevant_rules)

    system_prompt = (
        "Ты строгий учитель русского языка. Проверь орфографию и грамматику текста.\n"
        "ОБЯЗАТЕЛЬНО опирайся на эти правила:\n"
        f"{rules_block}\n\n"
        "ПРАВИЛА ОТВЕТА:\n"
        "1. Исправляй только написание слова, НЕ заменяй слова синонимами и НЕ склеивай два слова в одно.\n"
        "   Например: 'низнау чиго' -> 'не знаю чего' (два слова!), а НЕ 'ничего'.\n"
        "2. Пунктуацию НЕ проверяй на этом шаге, только слова.\n"
        "3. Для КАЖДОЙ ошибки заполни: word, correct, type, comment.\n"
        "4. type: строго 'орфография' или 'грамматика'.\n"
        "5. comment: только из списка правил выше. Если правило не подходит к изменившейся букве — напиши кратко по сути.\n"
        "6. grade: строка от '2' до '5'.\n"
        "Ответ — ТОЛЬКО валидный JSON без markdown:\n"
        '{"errors": [{"word": "...", "correct": "...", "type": "...", "comment": "..."}], '
        '"grade": "2", "summary": "..."}'
    )
    answer = ask_gigachat(token, system_prompt, "Текст ученика:\n" + text)
    data = extract_json(answer) or {}
    return {
        "errors": data.get("errors", []),
        "grade": data.get("grade", "?"),
        "summary": data.get("summary", "Не удалось разобрать ответ ИИ"),
    }


def check_punctuation(token, text):
    """Второй запрос: только пунктуация по уже исправленному тексту."""
    relevant_rules = find_relevant_rules(text, "пунктуация", k=2)
    rules_block = "\n".join(f"- {r}" for r in relevant_rules)

    system_prompt = (
        "Ты учитель русского языка. Проверь ТОЛЬКО пунктуацию в тексте.\n"
        "Текст уже проверен на орфографию, слова в нём правильные.\n"
        "ОБЯЗАТЕЛЬНО опирайся на эти правила:\n"
        f"{rules_block}\n\n"
        "Найди, где не хватает запятых или других знаков.\n"
        "Для каждой ошибки заполни: word (фрагмент как было), correct (как надо, со знаком), "
        "type ('пунктуация'), comment (коротко почему).\n"
        "ЗАПРЕЩЕНЫ отписки: 'ошибка', 'нужно исправить', а также правки пробелов без знаков препинания.\n"
        "Ответ — ТОЛЬКО валидный JSON:\n"
        "Также проверь стыки между законченными частями речи: если рядом идут две мысли/действия "
        "(например, 'бегу, бегу не знаю'), между ними тоже нужна запятая или тире. \n"
        '{"errors": [{"word": "...", "correct": "...", "type": "пунктуация", "comment": "..."}]}'
    )
    answer = ask_gigachat(token, system_prompt, "Текст ученика:\n" + text)
    data = extract_json(answer) or {}
    return {"errors": data.get("errors", [])}


def check_text(text):
    """Два запроса к GigaChat: орфография -> пунктуация."""
    token = get_token()

    spelling = check_spelling(token, text)
    spelling_errors = normalize_errors(spelling.get("errors", []))

    # Сами применяем исправления слов ко всем вхождениям
    corrected = apply_corrections(text, spelling_errors)

    # Проверяем пунктуацию на уже исправленном тексте
    punct = check_punctuation(token, corrected)
    punct_errors = normalize_errors(punct.get("errors", []))

    # Финальный текст: применяем пунктуационные правки
    final_text = apply_corrections(corrected, punct_errors)

    return {
        "errors": spelling_errors + punct_errors,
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
    app.run(debug=True, use_reloader=False)