"""Безопасное отображение результатов в интерфейсе Flow.

Все данные из текста, модели и замечаний экранируются перед выводом HTML.
Подсветка только визуальная: не меняет исправления, рассчитанные checker.py.
"""
from collections import Counter
from difflib import SequenceMatcher
from html import escape
import re


def safe(value):
    return escape(str(value if value is not None else ""))


def highlighted_result(original, corrected):
    # Слова целиком, знаки препинания отдельно; пробелы и строки не теряются.
    tokenize = lambda text: re.findall(r"\w+|[^\w\s]|\s+", text)
    before, after = tokenize(original), tokenize(corrected)
    pieces = []
    for tag, _, _, start, end in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        part = safe("".join(after[start:end]))
        pieces.append(f'<strong>{part}</strong>' if tag != "equal" and part else part)
    return '<div class="corrected-text">' + "".join(pieces) + "</div>"


def highlighted_source(source, errors):
    # При пересечении орфографии и пунктуации разметка не дублирует символы.
    marks = [0] * len(source)
    for err in errors:
        start, end = err.get("source_start"), err.get("source_end")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end <= len(source):
            continue
        priority = 1 if err.get("type") == "пунктуация" else 2
        for index in range(start, end):
            marks[index] = max(marks[index], priority)
    pieces = []
    start = 0
    while start < len(source):
        end = start + 1
        while end < len(source) and marks[end] == marks[start]:
            end += 1
        part = safe(source[start:end])
        css = {1: "punct-mark", 2: "word-mark"}.get(marks[start])
        pieces.append(f'<span class="{css}">{part}</span>' if css else part)
        start = end
    return '<div class="original-text">' + "".join(pieces) + "</div>"


def workflow_step(mode, text, valid_photo, result):
    """Только реальные действия определяют активный этап."""
    if mode == "Фото" and not valid_photo:
        return 1
    if not text.strip():
        return 2 if mode == "Фото" and valid_photo else 1
    if "[неразборчиво]" in text.casefold():
        return 2
    if mode == "Фото" or result is not None:
        return 3
    return 2


def steps_markup(mode, stage):
    labels = [
        ("Загрузка", "Фото или текст"),
        ("Распознавание", "Сверка с оригиналом") if mode == "Фото"
        else ("Подготовка", "Редактирование текста"),
        ("Проверка", "Ошибки и оценка"),
    ]
    parts = ['<div class="flow-steps" aria-label="Этапы проверки">']
    for number, (title, hint) in enumerate(labels, 1):
        state = "done" if number < stage else ("active" if number == stage else "pending")
        marker = "✓" if state == "done" else str(number)
        current = ' aria-current="step"' if state == "active" else ''
        parts.append(f'<div class="flow-step {state}"{current}><div class="step-number">{marker}</div>'
                     f'<div><div class="step-title">{title}</div><div class="step-hint">{hint}</div></div></div>')
    return "".join(parts) + "</div>"


def summary_markup(result):
    errors = result.get("errors", [])
    grade = result.get("grade")
    warnings = result.get("warnings", [])
    counts = Counter(error.get("type") for error in errors)
    grade_value = safe(grade) + " / 5" if grade is not None else "—"
    headline = f"Замечаний: {len(errors)}" if errors else "Ошибок не найдено"
    if warnings:
        headline = "Проверка с предупреждениями"
    description = safe(result.get("summary", ""))
    counts_text = " · ".join(f"{label}: {counts[kind]}" for kind, label in
                             (("орфография", "Орфография"), ("пунктуация", "Пунктуация"), ("грамматика", "Грамматика")))
    return (
        '<div class="grade-card"><div class="grade-score"><b>' + grade_value +
        '</b><small>' + ("Оценка" if grade is not None else "нет оценки") +
        '</small></div><div class="grade-details"><h3>' + headline + '</h3>'
        '<div class="muted small">' + counts_text + '</div><div class="muted small">' +
        description + '</div></div></div>'
    )


def issues_markup(result):
    errors = result.get("errors", [])
    warnings = result.get("warnings", [])
    parts = ['<div class="findhead">Замечания <span>' + str(len(errors)) + '</span></div>']
    for err in errors:
        kind = err.get("type", "другое")
        css = "punct" if kind == "пунктуация" else "word"
        position = f'Строка {safe(err.get("line", "—"))}, поз. {safe(err.get("column", "—"))}'
        parts.append(
            f'<div class="issue"><i class="flag {css}"></i><div class="issue-content">'
            f'<div class="issuehead"><div><s>{safe(err.get("word"))}</s> <span class="arrow">→</span> '
            f'<strong>{safe(err.get("correct"))}</strong></div><span class="tag">{safe(kind).capitalize()}</span></div>'
            f'<div class="issue-comment">{safe(err.get("comment"))}</div><div class="position">{position}</div></div></div>'
        )
    if not errors:
        parts.append('<p class="muted small">' + ("Нет подтверждённых замечаний." if warnings else "Обе проверки завершены.") + '</p>')
    return '<div class="result-content">' + "".join(parts) + "</div>"


def result_markup(result):
    return summary_markup(result) + issues_markup(result)
