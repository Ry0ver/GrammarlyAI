"""Проверка текста двумя независимыми запросами к GigaChat."""
import json
import re
from collections import Counter

import prompts

WORD_TYPES = {"орфография", "грамматика"}
PUNCTUATION_TYPES = {"пунктуация"}
ALLOWED_TYPES = WORD_TYPES | PUNCTUATION_TYPES


class CheckError(Exception):
    """Некорректный ответ модели; оценку выставлять нельзя."""


def extract_json(answer):
    if not isinstance(answer, str):
        return None
    answer = answer.strip()
    if answer.startswith("```"):
        answer = re.sub(r"^\`\`\`(?:json)?\s*|\s*\`\`\`$", "", answer, flags=re.IGNORECASE)
    try:
        data = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _word_tokens(value):
    # Сравниваем точно: регистр и ё/е тоже не должны меняться на втором этапе.
    return re.findall(r"\w+", value)


def _punctuation(value, ignore_hyphens=False):
    chars = re.findall(r"[^\w\s]", value)
    if ignore_hyphens:
        chars = [ch for ch in chars if ch not in "-‐‑"]
    return chars


def _is_word(char):
    return char.isalnum() or char == "_"


def _positions(text, fragment):
    """Точное совпадение, не часть более длинного слова, без нормализации текста."""
    positions = []
    offset = 0
    while True:
        start = text.find(fragment, offset)
        if start == -1:
            return positions
        end = start + len(fragment)
        left = start > 0 and _is_word(fragment[0]) and _is_word(text[start - 1])
        right = end < len(text) and _is_word(fragment[-1]) and _is_word(text[end])
        if not left and not right:
            positions.append(start)
        offset = start + 1


def _minimal_edit(word, corrected, start):
    """Отделяет реально изменённые символы от контекста вокруг ошибки."""
    prefix = 0
    while prefix < min(len(word), len(corrected)) and word[prefix] == corrected[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < min(len(word) - prefix, len(corrected) - prefix)
           and word[len(word) - suffix - 1] == corrected[len(corrected) - suffix - 1]):
        suffix += 1
    return start + prefix, start + len(word) - suffix, corrected[prefix:len(corrected) - suffix]


def _validate_errors(errors, source, allowed_types):
    if not isinstance(errors, list):
        raise CheckError("Поле errors должно быть списком.")
    if len(errors) > len(source) * 2 + 1:
        raise CheckError("Слишком много исправлений.")
    result, seen = [], set()
    for item in errors:
        if not isinstance(item, dict):
            raise CheckError("Ошибка должна быть объектом JSON.")
        word, correct = item.get("word"), item.get("correct")
        err_type, comment = item.get("type"), item.get("comment")
        minor = item.get("minor", False)
        if (not isinstance(word, str) or not word.strip() or not isinstance(correct, str)
                or word == correct or not isinstance(err_type, str) or err_type not in allowed_types
                or not isinstance(comment, str) or not comment.strip() or type(minor) is not bool):
            raise CheckError("Неверные поля или категория исправления.")
        if word.count("\n") != correct.count("\n"):
            raise CheckError("Нельзя менять границы абзацев.")
        positions = _positions(source, word)
        occurrence = item.get("occurrence")
        if occurrence is None and len(positions) == 1:
            occurrence = 1
        if type(occurrence) is not int or not 1 <= occurrence <= len(positions):
            raise CheckError("Исходный фрагмент отсутствует или неоднозначен: укажи occurrence.")
        start = positions[occurrence - 1]
        if err_type == "пунктуация":
            if _word_tokens(word) != _word_tokens(correct):
                raise CheckError("Пунктуационная правка меняет слова.")
            if _punctuation(word) == _punctuation(correct):
                raise CheckError("Пунктуационная правка не меняет знаки.")
        elif _punctuation(word, True) != _punctuation(correct, True):
            raise CheckError("На первом этапе нельзя менять знаки препинания.")
        elif word.split() == correct.split() and _punctuation(word) == _punctuation(correct):
            raise CheckError("Правка не меняет написание или грамматику.")
        lo, hi, replacement = _minimal_edit(word, correct, start)
        key = (lo, hi, replacement, err_type)
        if key in seen:
            continue
        seen.add(key)
        result.append({
            "word": word, "correct": correct, "type": err_type,
            "comment": comment.strip(), "minor": minor,
            "start": start, "end": start + len(word), "occurrence": occurrence,
            "edit_start": lo, "edit_end": hi, "replacement": replacement,
        })
    result.sort(key=lambda e: (e["edit_start"], e["edit_end"]))
    last = None
    for item in result:
        if last is not None and (item["edit_start"] < last["edit_end"]
                or (item["edit_start"] == last["edit_start"] and item["edit_end"] == last["edit_end"])):
            raise CheckError("Исправления пересекаются или противоречат друг другу.")
        last = item
    return result


def ask_errors(llm, system_prompt, text, allowed_types):
    feedback = ""
    for _ in range(2):
        data = extract_json(llm.ask(system_prompt + feedback, prompts.wrap_text(text)))
        try:
            if data is None:
                raise CheckError("Ожидается один JSON-объект.")
            return _validate_errors(data.get("errors"), text, allowed_types)
        except CheckError as error:
            feedback = "\nПредыдущий ответ не прошёл техническую проверку: " + str(error) + " Верни полный исправленный JSON."
    stage = "пунктуации" if allowed_types == PUNCTUATION_TYPES else "орфографии и грамматики"
    raise CheckError(f"Не удалось подтвердить результат проверки {stage}. Попробуйте ещё раз.")


def edit_distance(left, right):
    """Расстояние Левенштейна: число вставок, удалений и замен символов."""
    left, right = left.casefold(), right.casefold()
    # Убираем совпадающий контекст, чтобы не считать его за правку.
    while left and right and left[0] == right[0]:
        left, right = left[1:], right[1:]
    while left and right and left[-1] == right[-1]:
        left, right = left[:-1], right[:-1]
    if len(left) > len(right):
        left, right = right, left
    row = list(range(len(left) + 1))
    for j, r in enumerate(right, 1):
        next_row = [j]
        for i, l in enumerate(left, 1):
            next_row.append(min(row[i] + 1, next_row[-1] + 1, row[i - 1] + (l != r)))
        row = next_row
    return row[-1]


def _as_input(item):
    return {key: item[key] for key in ("word", "correct", "type", "comment", "minor", "occurrence")}


def review_word_edits(llm, text, errors):
    """Проверяем существенные изменения букв отдельно от основного анализа.
    Программа ранжирует варианты, но не придумывает правки без модели.
    """
    targets = {i: item for i, item in enumerate(errors)
               if edit_distance(item["word"], item["correct"]) > 1}
    if not targets:
        return errors, []
    payload = json.dumps({
        "text": text,
        "candidates": [dict(id=i, **_as_input(e), start=e["start"])
                       for i, e in targets.items()],
    }, ensure_ascii=False)
    feedback = ""
    for _ in range(2):
        data = extract_json(llm.ask(prompts.SPELLING_REVIEW + feedback, payload))
        try:
            reviews = data.get("reviews") if data else None
            if not isinstance(reviews, list):
                raise CheckError("Нужен список reviews.")
            chosen, warnings = {}, []
            for review in reviews:
                if not isinstance(review, dict):
                    raise CheckError("Нужен объект review.")
                i, options = review.get("id"), review.get("options")
                if type(i) is not int or i not in targets or i in chosen or not isinstance(options, list) or len(options) > 10:
                    raise CheckError("Неверные идентификаторы или варианты.")
                source = targets[i]
                if not options:
                    chosen[i] = None
                    warnings.append(f'Спорное исправление «{source["word"]}» оставлено без изменения.')
                    continue
                candidates = []
                for option in options:
                    if not isinstance(option, dict):
                        raise CheckError("Неверный вариант исправления.")
                    item = dict(_as_input(source), correct=option.get("correct"), comment=option.get("comment"))
                    validated = _validate_errors([item], text, WORD_TYPES)[0]
                    distance = edit_distance(source["word"], validated["correct"])
                    if distance <= edit_distance(source["word"], source["correct"]):
                        candidates.append((distance, validated))
                if not candidates:
                    chosen[i] = None
                    warnings.append(f'Для «{source["word"]}» нет достаточно близкого подтверждённого варианта.')
                else:
                    # При равенстве расстояния учитываем порядок модели (контекст).
                    chosen[i] = min(candidates, key=lambda x: x[0])[1]
            if chosen.keys() != targets.keys():
                raise CheckError("Не все спорные исправления проверены.")
            merged = [chosen.get(i, item) for i, item in enumerate(errors)]
            validated = _validate_errors([_as_input(e) for e in merged if e is not None], text, WORD_TYPES)
            return validated, warnings
        except CheckError as error:
            feedback = "\nПредыдущий ответ не прошёл проверку: " + str(error) + " Верни полный JSON."
    # Не выдаём неподтверждённую подмену слова. Продолжаем пунктуацию.
    remaining = [item for i, item in enumerate(errors) if i not in targets]
    warnings = [f'Не удалось подтвердить спорное исправление «{e["word"]}».'
                for e in targets.values()]
    return remaining, warnings


def _source_range(mapping, start, end):
    selected = mapping[start:end]
    if selected:
        return min(x[0] for x in selected), max(x[1] for x in selected)
    anchor = mapping[start][0] if start < len(mapping) else (mapping[-1][1] if mapping else 0)
    return anchor, anchor


def apply_edits(text, errors, mapping):
    """Вид исправленного текста определяется только проверенными правками.
    Сохраняет соответствие символов исходному тексту для второго этапа.
    """
    parts, new_mapping, cursor = [], [], 0
    for item in errors:
        lo, hi, replacement = item["edit_start"], item["edit_end"], item["replacement"]
        parts.extend((text[cursor:lo], replacement))
        new_mapping.extend(mapping[cursor:lo])
        orig = _source_range(mapping, lo, hi)
        new_mapping.extend([orig] * len(replacement))
        cursor = hi
    parts.append(text[cursor:])
    new_mapping.extend(mapping[cursor:])
    return "".join(parts), new_mapping


def _annotate(errors, source, mapping, stage):
    for error in errors:
        start, end = _source_range(mapping, error["start"], error["end"])
        error.update({
            "source_start": start, "source_end": end,
            "source_fragment": source[start:end],
            "line": source.count("\n", 0, start) + 1,
            "column": start - source.rfind("\n", 0, start),
            "stage": stage,
        })


def grade_work(errors):
    """Ориентировочная оценка по прежним нормам, не официальный школьный балл."""
    o = sum(0.5 if e.get("minor") else 1 for e in errors if e["type"] != "пунктуация")
    p = sum(0.5 if e.get("minor") else 1 for e in errors if e["type"] == "пунктуация")
    if o + p <= 0.5:
        return "5"
    if (o <= 2 and p <= 2) or (o <= 1 and p <= 3) or (o == 0 and p <= 4) or (o <= 3 and p <= 1):
        return "4"
    if (o <= 4 and p <= 4) or (o <= 3 and p <= 5) or (o == 0 and p <= 7):
        return "3"
    return "2"


def check_text(text, llm):
    """Сначала слова, затем отдельная пунктуация на исправленных словах."""
    mapping = [(i, i + 1) for i in range(len(text))]
    words = ask_errors(llm, prompts.WORD_CHECK, text, WORD_TYPES)
    words, warnings = review_word_edits(llm, text, words)
    _annotate(words, text, mapping, "слова")
    normalized, normalized_mapping = apply_edits(text, words, mapping)
    punct = ask_errors(llm, prompts.PUNCTUATION_CHECK, normalized, PUNCTUATION_TYPES)
    _annotate(punct, text, normalized_mapping, "пунктуация")
    corrected, _ = apply_edits(normalized, punct, normalized_mapping)
    errors = sorted(words + punct, key=lambda e: (e["source_start"], e["source_end"], e["stage"]))
    counts = Counter(e["type"] for e in errors)
    summary = ("Найдены ошибки: " + ", ".join(f"{key} — {counts[key]}" for key in
                ("орфография", "грамматика", "пунктуация") if counts[key]) + "."
               if errors else "По результатам двух проверок ошибок не найдено.")
    if warnings:
        if not errors:
            summary = "Подтверждённых ошибок не найдено."
        summary += " Проверка спорных слов не завершена; оценка не выставлена."
    return {"errors": errors, "grade": None if warnings else grade_work(errors),
            "summary": summary, "corrected_text": corrected, "warnings": warnings}
