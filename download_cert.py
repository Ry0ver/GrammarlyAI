"""Скачивает корневой сертификат НУЦ Минцифры для GrammarlyAI.

Положите сюда же, где app_streamlit.py и .env.
Запуск вручную: python download_cert.py
Приложение не запускает, системные сертификаты не меняет.

Официальная инструкция:
https://developers.sber.ru/docs/ru/gigachat/certificates
"""
import argparse
import hashlib
import ssl
import sys
import time
from pathlib import Path
from urllib.request import build_opener, HTTPSHandler, HTTPRedirectHandler

URL = "https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt"
ROOT = Path(__file__).resolve().parent
LIMIT = 64 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Источник сертификата перенаправил запрос. Скачайте вручную с Госуслуг.")


def download(certifi):
    # Не отключаем TLS даже при скачивании доверенного сертификата.
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    opener = build_opener(HTTPSHandler(context=context), NoRedirect())
    with opener.open(URL, timeout=30) as response:
        return response.read(LIMIT + 1)


def validate_root(data):
    if len(data) > LIMIT:
        raise ValueError("Слишком большой файл сертификата.")
    pem = data.decode("ascii").strip()
    if (pem.count("-----BEGIN CERTIFICATE-----") != 1
            or pem.count("-----END CERTIFICATE-----") != 1
            or not pem.startswith("-----BEGIN CERTIFICATE-----")
            or not pem.endswith("-----END CERTIFICATE-----")):
        raise ValueError("Ожидался один корневой сертификат в формате PEM.")
    der = ssl.PEM_cert_to_DER_cert(pem)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_verify_locations(cadata=pem)
    certs = context.get_ca_certs()
    if len(certs) != 1:
        raise ValueError("Файл не является сертификатом центра сертификации.")
    info = certs[0]
    names = {key: value for group in info["subject"] for key, value in group}
    if names.get("commonName") != "Russian Trusted Root CA" or info["subject"] != info["issuer"]:
        raise ValueError("Ожидался Russian Trusted Root CA.")
    if not (ssl.cert_time_to_seconds(info["notBefore"]) <= time.time()
            <= ssl.cert_time_to_seconds(info["notAfter"])):
        raise ValueError("Срок действия сертификата недействителен.")
    return pem.encode("ascii") + b"\n", hashlib.sha256(der).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Скачать сертификат для GrammarlyAI, без запуска приложения.")
    parser.add_argument("--from-file", type=Path, help="Сертификат, скачанный вручную с официального сайта Госуслуг.")
    args = parser.parse_args()
    try:
        import certifi
        from dotenv import set_key
    except ImportError:
        print("Установите зависимости проекта: python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    try:
        if not (ROOT / "app_streamlit.py").is_file():
            raise ValueError("Положите download_cert.py в корень проекта рядом с app_streamlit.py.")
        data = args.from_file.read_bytes() if args.from_file else download(certifi)
        pem, fingerprint = validate_root(data)
        folder = ROOT / "certs"
        folder.mkdir(exist_ok=True)
        cert = folder / "russian_trusted_root_ca.crt"
        bundle = folder / "gigachat-ca.pem"
        # Сохраняем стандартные доверенные CA и добавляем российский корневой.
        combined = Path(certifi.where()).read_bytes().rstrip() + b"\n" + pem
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=combined.decode("ascii"))
        for path, content in ((cert, pem), (bundle, combined)):
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_bytes(content)
            temp.replace(path)
        # Изменяем только нужную переменную. Ключ и остальные настройки не выводим.
        env = ROOT / ".env"
        if env.is_symlink():
            raise ValueError("Файл .env является ссылкой; укажите путь к CA вручную.")
        if not env.exists():
            env.touch(mode=0o600)
        success, _, _ = set_key(str(env), "GIGACHAT_CA_BUNDLE", bundle.as_posix())
        if not success:
            raise RuntimeError("Не удалось записать путь к CA в .env.")
        print("Сертификат сохранён:", cert.name)
        print("SHA-256:", fingerprint)
        print("GIGACHAT_CA_BUNDLE настроен. Приложение не запущено.")
        return 0
    except Exception as error:
        print(f"Не удалось настроить сертификат: {error}", file=sys.stderr)
        print("Если скачивание не проходит проверку TLS, скачайте корневой PEM-сертификат "
              "на официальном сайте Госуслуг и используйте --from-file <путь к файлу>.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
