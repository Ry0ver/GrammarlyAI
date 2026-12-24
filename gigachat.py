"""Клиент GigaChat API."""
import threading
import time
import uuid

import requests

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"


class GigaChat:
    def __init__(self, auth_key, model=None, ca_bundle=None):
        self.auth_key = auth_key
        self.model = model or "GigaChat-3-Ultra"
        # По умолчанию requests проверяет TLS своим набором доверенных CA.
        # При необходимости можно явно указать путь к CA bundle.
        self.verify = ca_bundle or True
        self._token = None
        self._expires = 0.0
        self._lock = threading.Lock()

    def _get_token(self, force=False):
        """Токен живёт 30 минут — переиспользуем его."""
        with self._lock:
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
            )
            r.raise_for_status()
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

    def ask(self, system_prompt, user_prompt):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.01,
        }
        for attempt in range(2):
            token = self._get_token(force=attempt > 0)
            r = requests.post(
                CHAT_URL,
                headers={"Authorization": f"Bearer {token}"},
                json=body,
                verify=self.verify,
                timeout=90,
            )
            if r.status_code != 401 or attempt:
                break
        r.raise_for_status()
        try:
            choice = r.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                # Проверка JSON повторит запрос, не выставляя оценку по обрезанному ответу.
                return ""
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("invalid content")
            return content
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise requests.RequestException("Некорректный ответ GigaChat.") from error
