"""Проверка орфографии, грамматики и пунктуации одним запросом к GigaChat."""
import json
import re

import prompts

ALLOWED_TYPES = {"орфография", "грамматика", "пунктуация"}


class CheckError(Exception):
    """Ответ модели не удалось разобрать или проверить."""


def extract_json(answer):
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(answer[start:end + 1])
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def ask_json(llm, system_prompt, user_prompt):
    for _ in range(2):
        data = extract_json(llm.ask(system_prompt, user_prompt))
        if data is not None and isinstance(data.get("errors"), list):
            return data
    raise CheckError("GigaChat вернул ответ в неверном формате. Попробуйте ещё раз.")


def words_of(value):
    """Токены слов; ё/е считаются эквивалентными для поиска фрагмента."""
    return re.findall(r"[а-яa-z0-9]+", str(value).lower().replace("ё", "е"))


def contains_word_sequence(text, fragment):
    source, wanted = words_of(text), words_of(fragment)
    if not wanted or len(wanted) > len(source):
        return False
    return any(source[i:i + len(wanted)] == wanted for i in range(len(source) - len(wanted) + 1))


def clean_errors(errors, source_text):
    """Минимальная структурная проверка, без словаря и эвристик сходства.

    Смысловую корректность и классификацию определяет GigaChat. Код лишь
    проверяет, что указанный исходный фрагмент действительно есть в работе,
    поля заполнены, а пунктуационная правка не меняет последовательность слов.
    """
    result, seen = [], set()
    for item in errors:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word", "")).strip()
        correct = str(item.get("correct", "")).strip()
        err_type = str(item.get("type", "")).strip().lower()
        comment = str(item.get("comment", "")).strip()
        if not word or not correct or word == correct or err_type not in ALLOWED_TYPES:
            continue
        if not contains_word_sequence(source_text, word):
            continue
        if err_type == "пунктуация" and words_of(word) != words_of(correct):
            continue
        key = (word.casefold(), correct.casefold(), err_type)
        if key in seen:
            continue
        seen.add(key)
        result.append({
            "word": word,
            "correct": correct,
            "type": err_type,
            "comment": comment or "GigaChat не предоставил объяснение.",
            "rule": "",
            "minor": bool(item.get("minor", False)),
        })
    return result


def grade_work(errors):
    """Ориентировочная оценка по нормам диктанта."""
    o = sum(0.5 if e.get("minor") else 1 for e in errors if e["type"] != "пунктуация")
    p = sum(0.5 if e.get("minor") else 1 for e in errors if e["type"] == "пунктуация")
    if o + p <= 0.5:
        return "5"
    if (o <= 2 and p <= 2) or (o <= 1 and p <= 3) or (o == 0 and p <= 4) or (o <= 3 and p <= 1):
        return "4"
    if (o <= 4 and p <= 4) or (o <= 3 and p <= 5) or (o == 0 and p <= 7):
        return "3"
    return "2"


def check_text(text, llm, rule_base=None):
    """Один полный анализ текста GigaChat: орфография + грамматика + пунктуация."""
    data = ask_json(llm, prompts.FULL_CHECK, prompts.wrap_text(text))
    errors = clean_errors(data["errors"], text)
    corrected = str(data.get("corrected_text", "")).strip()
    if not corrected:
        raise CheckError("GigaChat не вернул исправленный текст. Попробуйте ещё раз.")
    summary = str(data.get("summary", "")).strip() or "Проверка выполнена."
    if not errors:
        # Не допускаем переписывания текста, если модель заявила, что ошибок нет.
        corrected = text
    return {
        "errors": errors,
        "grade": grade_work(errors),
        "summary": summary,
        "corrected_text": corrected,
    }
