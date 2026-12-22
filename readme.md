# GrammarlyAI

Веб-сервис для автоматической проверки домашних заданий по русскому языку
с использованием GigaChat и локального векторного поиска правил (RAG).

## Возможности
- Проверка орфографии, грамматики и пунктуации через GigaChat API
- Локальная база правил русского языка с векторным поиском (ChromaDB + rubert-tiny2)
- Исправление «ленивых» комментариев ИИ и вывод итогового исправленного текста

## Стек
- Python 3.10+
- Flask
- GigaChat API (Сбер)
- ChromaDB (векторная БД)
- Sentence Transformers (`cointegrated/rubert-tiny2`)

## Установка и запуск
1. Создай виртуальное окружение: `python -m venv venv`
2. Активируй его и установи зависимости: `pip install -r requirements.txt`
3. Скачай модель эмбеддингов:
   `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('cointegrated/rubert-tiny2')"`
4. Создай `.env` с `GIGACHAT_AUTH_KEY`
5. Собери векторную базу правил: `python build_db.py`
6. Запусти сервер: `python app.py`
7. Открой http://127.0.0.1:5000

## Структура проекта
- `app.py` — Flask-сервер, логика проверки и RAG-поиска
- `build_db.py` — скрипт сборки векторной базы из `rules.json`
- `rules.json` — база правил русского языка
- `rules_db/` — локальная векторная база (создаётся автоматически)