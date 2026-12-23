"""Тесты без интернета и ключа: python -m pytest"""
import json
import sys
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checker import CheckError, check_text, clean_errors, grade_work  # noqa: E402


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def ask(self, system_prompt, user_prompt):
        self.calls += 1
        answer = self.answers.pop(0)
        return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def err(word, correct, type_="орфография", comment="объяснение"):
    return {"word": word, "correct": correct, "type": type_, "comment": comment}


def test_single_request_finds_spelling_grammar_and_punctuation_together():
    llm = FakeLLM({
        "errors": [
            err("Бягу", "Бегу", "орфография"),
            err("низнау", "не знаю", "орфография"),
            err("чиго", "чего", "орфография"),
            err("хачу", "хочу", "орфография"),
            err("Бягу бягу", "Бягу, бягу", "пунктуация"),
        ],
        "summary": "Повтори написание слов и запятые в сложных предложениях.",
        "corrected_text": "Бегу, бегу, не знаю, чего хочу.",
    })
    result = check_text("Бягу бягу низнау чиго хачу", llm)
    assert llm.calls == 1
    assert len(result["errors"]) == 5
    assert result["errors"][-1]["type"] == "пунктуация"
    assert result["corrected_text"] == "Бегу, бегу, не знаю, чего хочу."


def test_punctuation_comma_added_in_one_model_response():
    llm = FakeLLM({
        "errors": [err("знаю что", "знаю, что", "пунктуация")],
        "summary": "Нужна запятая перед придаточной частью.",
        "corrected_text": "Я знаю, что ты придёшь.",
    })
    result = check_text("Я знаю что ты придёшь.", llm)
    assert llm.calls == 1
    assert result["corrected_text"] == "Я знаю, что ты придёшь."
    assert len(result["errors"]) == 1


def test_punctuation_comma_removed():
    llm = FakeLLM({
        "errors": [err("мама, и папа", "мама и папа", "пунктуация")],
        "summary": "Лишняя запятая не нужна.",
        "corrected_text": "Дома мама и папа.",
    })
    result = check_text("Дома мама, и папа.", llm)
    assert result["corrected_text"] == "Дома мама и папа."
    assert result["errors"][0]["type"] == "пунктуация"


def test_no_errors_keeps_original_text():
    source = "Сегодня хорошая погода."
    llm = FakeLLM({"errors": [], "summary": "Ошибок нет.", "corrected_text": source})
    result = check_text(source, llm)
    assert result["corrected_text"] == source
    assert result["grade"] == "5"


def test_invalid_punctuation_word_change_is_rejected():
    errors = [err("знаю что", "понимаю, что", "пунктуация")]
    assert clean_errors(errors, "Я знаю что ты придёшь.") == []


def test_nonexistent_fragment_is_rejected():
    errors = [err("собака", "кошка")]
    assert clean_errors(errors, "На улице идёт дождь.") == []


def test_bad_json_is_not_a_five():
    with pytest.raises(CheckError):
        check_text("Кот спит.", FakeLLM("не знаю", "опять не json"))


@pytest.mark.parametrize("orf,punct,grade", [
    (0, 0, "5"), (1, 0, "4"), (2, 2, "4"), (3, 0, "4"),
    (4, 4, "3"), (0, 7, "3"), (5, 5, "2"),
])
def test_grades(orf, punct, grade):
    errors = ([{"type": "орфография", "minor": False}] * orf
              + [{"type": "пунктуация", "minor": False}] * punct)
    assert grade_work(errors) == grade
