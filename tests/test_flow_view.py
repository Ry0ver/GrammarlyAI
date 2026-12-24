from html.parser import HTMLParser
from flow_view import highlighted_source, highlighted_result, result_markup


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
    def handle_data(self, data):
        self.parts.append(data)


def visible(html):
    parser = VisibleText()
    parser.feed(html)
    return "".join(parser.parts)


def test_overlapping_highlights_do_not_duplicate_source():
    text = "Я пашла домой а мама спала."
    errors = [
        {"source_start": 2, "source_end": 7, "type": "орфография"},
        {"source_start": 0, "source_end": 15, "type": "пунктуация"},
    ]
    markup = highlighted_source(text, errors)
    assert visible(markup) == text
    assert "word-mark" in markup and "punct-mark" in markup


def test_corrected_highlight_preserves_text_and_escapes_markup():
    corrected = "Я пошла, <script>alert(1)</script>"
    markup = highlighted_result("Я пашла <script>alert(1)</script>", corrected)
    assert visible(markup) == corrected
    assert "<script>" not in markup


def test_result_escapes_model_fields():
    markup = result_markup({"errors": [{"word": "<img src=x>", "correct": "правильно",
        "type": "орфография", "comment": "<script>bad</script>", "line": 1, "column": 4}],
        "grade": "4", "summary": "<b>message</b>"})
    assert "<img" not in markup and "<script>" not in markup and "&lt;b&gt;" in markup
    assert "поз. 4" in markup


def test_no_grade_when_warnings():
    markup = result_markup({"errors": [], "grade": None, "warnings": ["Проверка не завершена."]})
    assert "нет оценки" in markup
    assert "Проверка с предупреждениями" in markup
    assert "Ошибок не найдено" not in markup


def test_steps_follow_text_and_photo():
    from flow_view import workflow_step, steps_markup
    assert workflow_step("Текст", "", False, None) == 1
    assert workflow_step("Текст", "Пример", False, None) == 2
    assert workflow_step("Текст", "Пример", False, {"errors": []}) == 3
    assert workflow_step("Фото", "", False, None) == 1
    assert workflow_step("Фото", "", True, None) == 2
    assert workflow_step("Фото", "[неразборчиво]", True, None) == 2
    assert workflow_step("Фото", "Пример", True, None) == 3
    markup = steps_markup("Фото", 3)
    assert markup.count('class="flow-step done"') == 2
    assert markup.count('aria-current="step"') == 1
    assert "Распознавание" in markup
