"""Flask и HTTP-клиент без настоящей сети."""
import json
import sys
from pathlib import Path

import pytest
import requests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as web
import gigachat
from test_checker import FakeLLM, err, response


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "AUTH_KEY", "synthetic-test")
    web.app.config["TESTING"] = True
    return web.app.test_client()


def test_web_mixed_errors(client, monkeypatch):
    model = FakeLLM(response(err("хачу", "хочу")), response(err("хочу чтобы", "хочу, чтобы", "пунктуация")))
    monkeypatch.setattr(web, "llm", model)
    r = client.post("/check", data={"text": "Я хачу чтобы он пришёл."})
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "Я хочу, чтобы он пришёл." in html
    assert "Орфография" in html or "орфография" in html
    assert "пунктуация" in html
    assert "Строка 1, позиция" in html
    assert "Исходно: хачу чтобы" in html


def test_web_invalid_punctuation_no_grade(client, monkeypatch):
    monkeypatch.setattr(web, "llm", FakeLLM(response(), "invalid", "invalid"))
    r = client.post("/check", data={"text": "Я знаю что ты придёшь."})
    html = r.get_data(as_text=True)
    assert "Не удалось подтвердить результат проверки пунктуации" in html
    assert "Оценка:" not in html
    assert "Я знаю что ты придёшь." in html


def test_web_length(client):
    assert "Слишком длинный текст" in client.post("/check", data={"text": "а" * 6001}).get_data(as_text=True)


def test_web_empty(client):
    assert "Введите текст работы" in client.post("/check", data={"text": " "}).get_data(as_text=True)


def test_missing_key(client, monkeypatch):
    monkeypatch.setattr(web, "AUTH_KEY", None)
    assert "Не задан GIGACHAT_AUTH_KEY" in client.post("/check", data={"text": "Текст"}).get_data(as_text=True)


class Response:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_http_target_and_token_reuse(monkeypatch):
    calls = []
    def post(url, **kw):
        calls.append((url, kw))
        if url == gigachat.OAUTH_URL:
            return Response({"access_token": "synthetic-token"})
        return Response({"choices": [{"message": {"content": '{"errors": []}'}}]})
    monkeypatch.setattr(gigachat.requests, "post", post)
    chat = gigachat.GigaChat("synthetic-key", ca_bundle="test-ca.pem")
    chat.ask("system", "user")
    chat.ask("system", "user")
    assert [url for url, _ in calls] == [gigachat.OAUTH_URL, "https://api.giga.chat/v1/chat/completions", "https://api.giga.chat/v1/chat/completions"]
    assert all(kw["verify"] == "test-ca.pem" for _, kw in calls)
    assert calls[1][1]["headers"]["Authorization"] == "Bearer synthetic-token"


def test_invalid_http_response(monkeypatch):
    def post(url, **kw):
        return Response({"access_token": "synthetic"}) if url == gigachat.OAUTH_URL else Response({"choices": []})
    monkeypatch.setattr(gigachat.requests, "post", post)
    with pytest.raises(requests.RequestException):
        gigachat.GigaChat("synthetic").ask("system", "user")


def test_truncated_response(monkeypatch):
    def post(url, **kw):
        return Response({"access_token": "synthetic"}) if url == gigachat.OAUTH_URL else Response({"choices": [{"finish_reason": "length", "message": {"content": "{"}}]})
    monkeypatch.setattr(gigachat.requests, "post", post)
    assert gigachat.GigaChat("synthetic").ask("system", "user") == ""


def test_web_uncertain_word_shows_warning_and_no_grade(client, monkeypatch):
    from test_checker import review
    monkeypatch.setattr(web, "llm", FakeLLM(response(err("пашла", "пришла")), review({"id": 0, "options": []}), response()))
    html = client.post("/check", data={"text": "Я пашла."}).get_data(as_text=True)
    assert "Оценка не выставлена" in html
    assert "Спорное исправление" in html
    assert "Я пришла." not in html
