# GrammarlyAI — проверка домашних заданий по русскому языку
# Flask + GigaChat (единая проверка текста)

import logging
import os

import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request

from checker import CheckError, check_text
from gigachat import GigaChat

load_dotenv()

MAX_TEXT_LENGTH = 6000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200_000

AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY")
llm = GigaChat(AUTH_KEY, os.getenv("GIGACHAT_MODEL"), os.getenv("GIGACHAT_CA_BUNDLE"))

if not AUTH_KEY:
    app.logger.warning("Не задан GIGACHAT_AUTH_KEY в .env")


def page(error=None, text=""):
    return render_template(
        "index.html",
        error=error,
        text=text,
        keys_missing=not AUTH_KEY,
        max_length=MAX_TEXT_LENGTH,
    )


@app.route("/")
def index():
    return page()


@app.route("/check", methods=["POST"])
def check():
    text = request.form.get("text", "").replace("\r\n", "\n").strip()
    if not AUTH_KEY:
        return page("Не задан GIGACHAT_AUTH_KEY. Проверь .env", text)
    if not text:
        return page("Введите текст работы")
    if len(text) > MAX_TEXT_LENGTH:
        return page(f"Слишком длинный текст: максимум {MAX_TEXT_LENGTH} символов.", text)
    try:
        result = check_text(text, llm)
    except CheckError as e:
        return page(str(e), text)
    except requests.RequestException:
        app.logger.warning("Ошибка запроса GigaChat")
        return page("Не удалось связаться с GigaChat. Проверь ключ, интернет и доверенные сертификаты.", text)
    return render_template("result.html", text=text, result=result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")
