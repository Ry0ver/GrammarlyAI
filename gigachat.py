"""Клиент GigaChat API."""
import threading
import time
import uuid
import os
import re
import requests

from image_ocr import (DEFAULT_OCR_MODEL, OCR_MODELS, OCR_PROMPT, OCRResult,
                       parse_ocr_answer, validate_image)

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"
FILES_URL = "https://api.giga.chat/v1/files"


class GigaChat:
    def __init__(self, auth_key, model=None, ca_bundle=None):
        self.auth_key = auth_key
        self.model = model or "GigaChat-3-Ultra"
        # Пустой путь означает стандартные доверенные CA, а не отключение TLS.
        self.verify = ca_bundle or os.getenv("GIGACHAT_CA_BUNDLE") or True
        self._token = None
        self._expires = 0.0
        self._lock = threading.Lock()

    def _get_token(self, force=False):
        """Токен живёт 30 минут — переиспользуем его."""
        with self._lock:
            if not self.auth_key:
                raise requests.RequestException("Не задан ключ авторизации GigaChat.")
            if not force and self._token and time.time() < self._expires - 60:
                return self._token
            r = requests.post(
                OAUTH_URL,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                    "RqUID": str(uuid.uuid4()),
                    "Authorization": f"Basic {self.auth_key}",
                },
                data={"scope": "GIGACHAT_API_PERS"},
                verify=self.verify,
                timeout=30,
                allow_redirects=False,
            )
            r.raise_for_status()
            if not 200 <= r.status_code < 300:
                raise requests.RequestException("Некорректный ответ авторизации GigaChat.")
            try:
                data = r.json()
                token = data["access_token"]
                if not isinstance(token, str) or not token:
                    raise ValueError("invalid token")
                expires_at = data.get("expires_at")  # миллисекунды
                expires = expires_at / 1000 if expires_at else time.time() + 25 * 60
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise requests.RequestException("Некорректный ответ авторизации GigaChat.") from error
            self._token = token
            self._expires = expires
            return self._token

    def _post(self, url, *, timeout=90, **kwargs):
        """Запрос к официальному API, однократное обновление токена при 401."""
        for attempt in range(2):
            token = self._get_token(force=attempt > 0)
            response = requests.post(
                url, headers={"Authorization": f"Bearer {token}"},
                verify=self.verify, timeout=timeout, allow_redirects=False, **kwargs,
            )
            if response.status_code != 401 or attempt:
                break
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise requests.RequestException("API вернул неожиданный статус.")
        return response

    @staticmethod
    def _content(response):
        try:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                return ""
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("invalid content")
            return content
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise requests.RequestException("Некорректный ответ GigaChat.") from error

    def ask(self, system_prompt, user_prompt):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.01,
        }
        return self._content(self._post(CHAT_URL, json=body))

    def recognize_image(self, image: bytes, *, model=DEFAULT_OCR_MODEL) -> OCRResult:
        """Загрузка фото, транскрипция и удаление именно загруженной копии."""
        mime = validate_image(image)
        if model not in OCR_MODELS:
            raise ValueError("Выберите GigaChat-2-Pro или GigaChat-2-Max для фото.")
        filename = "homework.jpg" if mime == "image/jpeg" else "homework.png"
        uploaded = self._post(FILES_URL, timeout=60, files={"file": (filename, image, mime)},
                              data={"purpose": "general"})
        try:
            file_id = uploaded.json()["id"]
            if not isinstance(file_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", file_id):
                raise ValueError("invalid file id")
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise requests.RequestException("GigaChat не вернул идентификатор загруженного фото.") from error

        text = None
        failure = None
        cleanup_warning = ""
        try:
            for attempt in range(2):
                prompt = OCR_PROMPT + (" Верни строго JSON с полем text." if attempt else "")
                body = {"model": model, "messages": [
                    {"role": "user", "content": prompt, "attachments": [file_id]}
                ], "temperature": 0.01, "stream": False}
                answer = self._content(self._post(CHAT_URL, json=body))
                try:
                    text = parse_ocr_answer(answer)
                    break
                except ValueError:
                    if attempt:
                        raise ValueError("Не удалось получить читаемую транскрипцию. Попробуйте более чёткое фото.")
        except (requests.RequestException, ValueError) as error:
            failure = error
        finally:
            # Не удаляем никакие другие файлы. Удаление выполняется и после ошибки OCR.
            try:
                self._post(f"{FILES_URL}/{file_id}/delete", timeout=30)
            except requests.RequestException:
                cleanup_warning = "Временное фото не удалось удалить из хранилища GigaChat."
        if failure is not None:
            if cleanup_warning:
                raise ValueError("Распознавание не завершено. " + cleanup_warning) from failure
            raise failure
        return OCRResult(text, cleanup_warning)
