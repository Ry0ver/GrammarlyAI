import json
from io import BytesIO

import pytest
import requests
from PIL import Image

import gigachat
from image_ocr import parse_ocr_answer, validate_image
from test_integration import Response

FILE_ID = "test-photo-123"


@pytest.fixture
def png():
    buf = BytesIO()
    Image.new("RGB", (240, 120), color="white").save(buf, format="PNG")
    return buf.getvalue()


def ok_text(text):
    return Response({"choices": [{"message": {"content": json.dumps({"text": text}, ensure_ascii=False)}}]})


def test_photo_upload_attachments_and_cleanup(monkeypatch, png):
    calls = []
    def post(url, **kw):
        calls.append((url, kw))
        if url == gigachat.OAUTH_URL:
            return Response({"access_token": "fake"})
        if url == gigachat.FILES_URL:
            return Response({"id": FILE_ID})
        if url == gigachat.CHAT_URL:
            return ok_text("Я пашла домой а мама спала.")
        return Response({"deleted": True})
    monkeypatch.setattr(gigachat.requests, "post", post)
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE", "")
    client = gigachat.GigaChat("test-key")
    result = client.recognize_image(png)
    assert result.text == "Я пашла домой а мама спала."
    assert not result.warning
    assert [u for u, _ in calls] == [gigachat.OAUTH_URL, gigachat.FILES_URL, gigachat.CHAT_URL,
                                     f"{gigachat.FILES_URL}/{FILE_ID}/delete"]
    assert calls[1][1]["files"]["file"] == ("homework.png", png, "image/png")
    assert calls[1][1]["data"] == {"purpose": "general"}
    body = calls[2][1]["json"]
    assert body["model"] == "GigaChat-2-Pro"
    assert body["messages"][0]["attachments"] == [FILE_ID]
    assert all(kw["verify"] is True and kw["allow_redirects"] is False for _, kw in calls)


def test_bad_image_doesnt_use_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid photo reached network")
    monkeypatch.setattr(gigachat.requests, "post", forbidden)
    with pytest.raises(ValueError):
        gigachat.GigaChat("fake").recognize_image(b"not an image")


def test_size_limit_before_network(monkeypatch):
    monkeypatch.setattr(gigachat.requests, "post", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(ValueError, match="15 МБ"):
        gigachat.GigaChat("fake").recognize_image(b"x"*15_000_001)


def test_invalid_ocr_response_retry_and_delete(monkeypatch, png):
    calls = []
    def post(url, **kw):
        calls.append(url)
        if url == gigachat.OAUTH_URL:
            return Response({"access_token": "fake"})
        if url == gigachat.FILES_URL:
            return Response({"id": FILE_ID})
        if url == gigachat.CHAT_URL:
            return Response({"choices": [{"message": {"content": "not JSON"}}]})
        return Response({"deleted": True})
    monkeypatch.setattr(gigachat.requests, "post", post)
    with pytest.raises(ValueError, match="транскрипцию"):
        gigachat.GigaChat("fake").recognize_image(png)
    assert calls.count(gigachat.FILES_URL) == 1
    assert calls.count(gigachat.CHAT_URL) == 2
    assert calls[-1] == f"{gigachat.FILES_URL}/{FILE_ID}/delete"


def test_failed_cleanup_warning_and_text_preserved(monkeypatch, png):
    def post(url, **kw):
        if url == gigachat.OAUTH_URL:
            return Response({"access_token": "fake"})
        if url == gigachat.FILES_URL:
            return Response({"id": FILE_ID})
        if url == gigachat.CHAT_URL:
            assert kw["json"]["model"] == "GigaChat-2-Max"
            return ok_text("Слова с фото.")
        return Response({}, status=503)
    monkeypatch.setattr(gigachat.requests, "post", post)
    result = gigachat.GigaChat("fake").recognize_image(png, model="GigaChat-2-Max")
    assert result.text == "Слова с фото."
    assert "не удалось удалить" in result.warning


def test_rejected_model_never_uploads(monkeypatch, png):
    monkeypatch.setattr(gigachat.requests, "post", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(ValueError, match="GigaChat-2-Pro"):
        gigachat.GigaChat("fake").recognize_image(png, model="GigaChat-3-Flash")


def test_error_cleanup_after_failed_chat(monkeypatch, png):
    calls = []
    def post(url, **kw):
        calls.append(url)
        if url == gigachat.OAUTH_URL:
            return Response({"access_token": "fake"})
        if url == gigachat.FILES_URL:
            return Response({"id": FILE_ID})
        if url == gigachat.CHAT_URL:
            return Response({}, status=403)
        return Response({"deleted": True})
    monkeypatch.setattr(gigachat.requests, "post", post)
    with pytest.raises(requests.HTTPError):
        gigachat.GigaChat("fake").recognize_image(png)
    assert calls[-1] == f"{gigachat.FILES_URL}/{FILE_ID}/delete"


def test_parse_text_and_original_errors():
    assert parse_ocr_answer('```json\n{"text":"Я пашла домой а мама спала."}\n```') == "Я пашла домой а мама спала."
    with pytest.raises(ValueError):
        parse_ocr_answer('{"text":""}')


def test_jpeg_and_invalid_type(png):
    assert validate_image(png) == "image/png"
    buf=BytesIO()
    Image.new("RGB",(20,20)).save(buf,format="JPEG")
    assert validate_image(buf.getvalue()) == "image/jpeg"
