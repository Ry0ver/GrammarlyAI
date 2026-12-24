"""Регрессии проверки: все ответы искусственные, сеть не используется."""
import json
import sys
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checker import CheckError, check_text, grade_work, extract_json


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def ask(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, json.loads(user_prompt)["text"]))
        answer = self.answers.pop(0)
        return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def err(word, correct, type_="орфография", occurrence=None, **extra):
    item = {"word": word, "correct": correct, "type": type_, "comment": "Объяснение правила.", "minor": False}
    if occurrence is not None:
        item["occurrence"] = occurrence
    return dict(item, **extra)


def response(*errors, **extra):
    return {"errors": list(errors), **extra}


def test_mixed_errors_punctuation_uses_corrected_words():
    source = "Я хачу знать что ты думаеш."
    llm = FakeLLM(response(err("хачу", "хочу"), err("думаеш", "думаешь")),
                  response(err("знать что", "знать, что", "пунктуация")))
    result = check_text(source, llm)
    assert len(llm.calls) == 2
    assert llm.calls[0][1] == source
    assert llm.calls[1][1] == "Я хочу знать что ты думаешь."
    assert "ЭТАП 2: только пунктуация" in llm.calls[1][0]
    assert len(result["errors"]) == 3
    assert result["corrected_text"] == "Я хочу знать, что ты думаешь."


def test_punctuation_context_contains_previously_misspelled_word():
    source = "Когда я пришол домой мама спала."
    llm = FakeLLM(response(err("пришол", "пришёл")), response(err("пришёл домой мама", "пришёл домой, мама", "пунктуация")))
    result = check_text(source, llm)
    assert result["corrected_text"] == "Когда я пришёл домой, мама спала."
    punct = next(x for x in result["errors"] if x["type"] == "пунктуация")
    assert punct["source_fragment"] == "пришол домой мама"
    assert source[punct["source_start"]:punct["source_end"]] == punct["source_fragment"]


def test_repeated_error_locations_preserved():
    text = "Я хачу спать.\nЯ хачу читать."
    result = check_text(text, FakeLLM(response(err("хачу", "хочу", occurrence=1), err("хачу", "хочу", occurrence=2)), response()))
    assert result["corrected_text"] == "Я хочу спать.\nЯ хочу читать."
    assert len(result["errors"]) == 2
    assert [(e["line"], e["column"]) for e in result["errors"]] == [(1, 3), (2, 3)]


def test_ambiguous_fragment_retry():
    text = "Я хачу спать. Я хачу читать."
    llm = FakeLLM(response(err("хачу", "хочу")), response(err("хачу", "хочу", occurrence=1), err("хачу", "хочу", occurrence=2)), response())
    assert len(check_text(text, llm)["errors"]) == 2
    assert "неоднозначен" in llm.calls[1][0]


def test_identical_duplicate_same_position_only_counted_once():
    item = err("хачу", "хочу")
    result = check_text("Я хачу.", FakeLLM(response(item, item), response()))
    assert len(result["errors"]) == 1


def test_no_errors_keeps_original_and_performs_both_stages():
    source = "Сегодня хорошая погода."
    llm = FakeLLM(response(), response())
    result = check_text(source, llm)
    assert result["corrected_text"] == source
    assert result["grade"] == "5"
    assert len(llm.calls) == 2


def test_model_rewritten_text_is_ignored():
    source = "Я хачу учиться."
    result = check_text(source, FakeLLM(response(err("хачу", "хочу"), corrected_text="Я не хочу учиться."), response()))
    assert result["corrected_text"] == "Я хочу учиться."


def test_grammar_and_punctuation_independent():
    text = "Я уверена что он придут."
    llm = FakeLLM(response(err("он придут", "он придёт", "грамматика")), response(err("уверена что", "уверена, что", "пунктуация")))
    result = check_text(text, llm)
    assert result["corrected_text"] == "Я уверена, что он придёт."


def test_removed_comma():
    source = "Дома мама, и папа."
    result = check_text(source, FakeLLM(response(), response(err("мама, и папа", "мама и папа", "пунктуация"))))
    assert result["corrected_text"] == "Дома мама и папа."


def test_added_period_and_comma_overlapping_context():
    source = "Я знаю что он спит"
    result = check_text(source, FakeLLM(response(), response(err("знаю что он", "знаю, что он", "пунктуация"), err("он спит", "он спит.", "пунктуация"))))
    assert result["corrected_text"] == "Я знаю, что он спит."
    assert len(result["errors"]) == 2


def test_punctuation_even_if_no_word_errors():
    text = "Я знаю что ты придёшь."
    result = check_text(text, FakeLLM(response(), response(err("знаю что", "знаю, что", "пунктуация"))))
    assert result["corrected_text"] == "Я знаю, что ты придёшь."


def test_punctuation_with_uncorrected_spelling():
    text = "Я знаю что ты придёш."
    result = check_text(text, FakeLLM(response(), response(err("знаю что", "знаю, что", "пунктуация"))))
    assert result["corrected_text"] == "Я знаю, что ты придёш."


def test_punctuation_cannot_change_words_retries():
    llm = FakeLLM(response(), response(err("знаю что", "понимаю, что", "пунктуация")), response(err("знаю что", "знаю, что", "пунктуация")))
    assert check_text("Я знаю что ты придёшь.", llm)["corrected_text"] == "Я знаю, что ты придёшь."
    assert "меняет слова" in llm.calls[-1][0]


@pytest.mark.parametrize("bad", [
    response(err("собака", "кошка")),
    response(err("хачу", "хочу", minor="false")),
    response(err("хачу", "хочу", occurrence=0)),
    response(err("хачу", "хочу", occurrence=True)),
    response(err("хачу", "хочу,", "орфография")),
    response(err("хачу", "хочу", "пунктуация")),
    response(err("хач", "хоч")),
    response(err("хачу", "хочу", comment=None)),
    {"errors": None},
    "не JSON",
    "null",
])
def test_bad_first_stage_does_not_award_five(bad):
    with pytest.raises(CheckError, match="орфографии"):
        check_text("Я хачу.", FakeLLM(bad, bad))


def test_bad_second_stage_does_not_award_partial_grade():
    bad = response(err("знаю что", "понимаю, что", "пунктуация"))
    with pytest.raises(CheckError, match="пунктуации"):
        check_text("Я знаю что ты придёшь.", FakeLLM(response(), bad, bad))


def test_conflicting_changes_rejected():
    bad = response(err("хачу", "хочу"), err("хачу", "могу"))
    with pytest.raises(CheckError):
        check_text("Я хачу.", FakeLLM(bad, bad))


def test_hyphen_and_separate_spelling():
    text = "Я незнаю как по русски."
    llm = FakeLLM(response(err("незнаю", "не знаю"), err("по русски", "по-русски")), response(err("знаю как", "знаю, как", "пунктуация")))
    assert check_text(text, llm)["corrected_text"] == "Я не знаю, как по-русски."


def test_input_markup_preserved():
    source = 'Тег <text> и </text>.\n"Пример".'
    llm = FakeLLM(response(), response())
    assert check_text(source, llm)["corrected_text"] == source
    assert llm.calls[0][1] == source


def test_json_fenced():
    assert extract_json('```json\n{"errors": []}\n```') == {"errors": []}


@pytest.mark.parametrize("orf,punct,grade", [(0, 0, "5"), (1, 0, "4"), (2, 2, "4"), (3, 0, "4"), (4, 4, "3"), (0, 7, "3"), (5, 5, "2")])
def test_grades(orf, punct, grade):
    errors = ([{"type": "орфография", "minor": False}] * orf + [{"type": "пунктуация", "minor": False}] * punct)
    assert grade_work(errors) == grade


def review(*entries):
    return {"reviews": list(entries)}


def option(correct, comment="Подтверждённое исправление."):
    return {"correct": correct, "comment": comment}


def test_pashla_wrong_replacement_reviewed_and_closest_chosen():
    source = "Я пашла домой а мама осталась."
    llm = FakeLLM(
        response(err("пашла", "пришла")),
        review({"id": 0, "options": [option("пришла"), option("пошла")]}),
        response(err("домой а", "домой, а", "пунктуация")),
    )
    result = check_text(source, llm)
    assert result["corrected_text"] == "Я пошла домой, а мама осталась."
    assert result["errors"][0]["correct"] == "пошла"
    assert result["warnings"] == []
    assert llm.calls[2][1] == "Я пошла домой а мама осталась."
    assert "пашла" in llm.calls[1][0]


def test_pryshla_correct_word_not_pashla_override():
    source = "Я прышла в школу."
    llm = FakeLLM(response(err("прышла", "пришла")), response())
    assert check_text(source, llm)["corrected_text"] == "Я пришла в школу."
    assert len(llm.calls) == 2


def test_normal_pashla_no_extra_request():
    llm = FakeLLM(response(err("пашла", "пошла")), response())
    assert check_text("Я пашла.", llm)["corrected_text"] == "Я пошла."
    assert len(llm.calls) == 2


def test_contextual_correction_not_hardcoded_one_word():
    llm = FakeLLM(
        response(err("Он пратил", "Он потерял")),
        review({"id": 0, "options": [option("Он тратил"), option("Он потерял")]}),
        response(),
    )
    assert check_text("Он пратил деньги.", llm)["corrected_text"] == "Он тратил деньги."


def test_review_does_not_add_unrelated_edits():
    llm = FakeLLM(response(err("пашла", "пришла")), review({"id": 0, "options": [option("пошла")]}, {"id": 99, "options": [option("собака")]}),
                  review({"id": 0, "options": [option("пошла")]}), response())
    assert check_text("Я пашла.", llm)["corrected_text"] == "Я пошла."


def test_uncertain_review_leaves_word_and_checks_punctuation():
    llm = FakeLLM(response(err("пашла", "пришла")), review({"id": 0, "options": []}),
                  response(err("домой а", "домой, а", "пунктуация")))
    result = check_text("Я пашла домой а мама осталась.", llm)
    assert result["corrected_text"] == "Я пашла домой, а мама осталась."
    assert result["grade"] is None
    assert "пашла" in result["warnings"][0]


def test_two_bad_reviews_no_unconfirmed_replacement():
    llm = FakeLLM(response(err("пашла", "пришла")), "bad", "bad", response())
    result = check_text("Я пашла.", llm)
    assert result["corrected_text"] == "Я пашла."
    assert result["grade"] is None


def test_review_cannot_add_punctuation_to_word_pass():
    llm = FakeLLM(response(err("пашла", "пришла")),
                  review({"id": 0, "options": [option("пошла,")]}),
                  review({"id": 0, "options": [option("пошла")]}), response())
    assert check_text("Я пашла.", llm)["corrected_text"] == "Я пошла."


def test_review_preserves_two_occurrences():
    llm = FakeLLM(response(err("пашла", "пришла", occurrence=1), err("пашла", "ушла", occurrence=2)),
                  review({"id": 1, "options": [option("пошла")]}, {"id": 0, "options": [option("пошла")]}), response())
    result = check_text("Я пашла. Я пашла.", llm)
    assert result["corrected_text"] == "Я пошла. Я пошла."
    assert len(result["errors"]) == 2


def test_further_spelling_not_preferred():
    llm = FakeLLM(response(err("пашла", "пришла")), review({"id": 0, "options": [option("переехала")]}), response())
    result = check_text("Я пашла.", llm)
    assert result["warnings"]
    assert result["corrected_text"] == "Я пашла."


def test_distance_ranks_similar_lexeme():
    from checker import edit_distance
    assert edit_distance("пашла", "пошла") == 1
    assert edit_distance("пашла", "пришла") == 2
