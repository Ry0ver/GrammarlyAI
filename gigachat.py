"""Клиент GigaChat API."""
import os
import threading
import time
import uuid

import requests
import urllib3

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"


class GigaChat:
    def __init__(self, auth_key, model=None, ca_bundle=None):
        self.auth_key = auth_key
        self.model = model or "GigaChat-2-Max"
        # По умолчанию используем системное хранилище доверенных сертификатов.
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
            data = r.json()
            self._token = data["access_token"]
            expires_at = data.get("expires_at")  # миллисекунды
            self._expires = expires_at / 1000 if expires_at else time.time() + 25 * 60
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
        return r.json()["choices"][0]["message"]["content"]
