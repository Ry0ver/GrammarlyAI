# Скрипт для создания векторной базы правил
import json
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Загружаем модель эмбеддингов (русскоязычная, компактная)
model = SentenceTransformer("cointegrated/rubert-tiny2")

# 2. Подключаем локальную векторную БД
client = chromadb.PersistentClient(path="./rules_db")

# 3. Создаём (или очищаем) коллекцию
collection = client.get_or_create_collection(name="russian_rules")

# 4. Читаем правила из JSON
with open("rules.json", "r", encoding="utf-8") as f:
    rules = json.load(f)

# 5. Векторизуем текст каждого правила и добавляем в базу
ids = []
documents = []
metadatas = []
embeddings = []

for r in rules:
    ids.append(r["id"])
    documents.append(r["text"])
    metadatas.append({
        "tag": r["tag"],
        "category": r["category"],
    })
    emb = model.encode(r["text"]).tolist()
    embeddings.append(emb)

collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas,
    embeddings=embeddings,
)

print(f"База готова. Загружено правил: {len(ids)}")