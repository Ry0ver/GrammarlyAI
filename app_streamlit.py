"""Grammarly AI — проверка домашних заданий по русскому языку (Streamlit)."""
import streamlit as st

# --- ПЕРВАЯ КОМАНДА STREAMLIT — set_page_config должна идет первой ---
st.set_page_config(
    page_title="Grammarly AI",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="collapsed"
)
# --------------------------------------------------------------

import hashlib
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from checker import CheckError, check_text
from gigachat import GigaChat
from image_ocr import DEFAULT_OCR_MODEL, OCR_MODELS, validate_image

load_dotenv()

MAX_TEXT_LENGTH = 6000
TEXT_MODELS = ("GigaChat-3-Ultra", "GigaChat-2-Pro", "GigaChat-2-Max", "GigaChat-2")


def error_message(error):
    """Понятные ошибки без тела сетевого ответа, ключей и иных секретов."""
    if isinstance(error, (CheckError, ValueError)):
        return str(error)
    if isinstance(error, requests.exceptions.SSLError):
        return "Не удалось проверить сертификат TLS. Запустите отдельно python download_cert.py и перезапустите Streamlit."
    if isinstance(error, requests.Timeout):
        return "GigaChat не ответил вовремя. Повторите позже."
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status == 401:
        return "GigaChat: проверьте ключ авторизации."
    if status == 403:
        return "GigaChat: выбранная модель или работа с файлами недоступна аккаунту."
    if status == 429:
        return "GigaChat: превышен лимит запросов. Повторите позже."
    if status in (400, 422):
        return "GigaChat отклонил запрос. Проверьте модель и формат изображения."
    return "Не удалось получить ответ GigaChat. Проверьте подключение и настройки."


def run_check(text, llm):
    try:
        return check_text(text, llm)
    except (CheckError, requests.RequestException, ValueError) as error:
        return {"failed": True, "summary": error_message(error)}
    except Exception:
        return {"failed": True, "summary": "Проверка не завершена. Повторите попытку."}


def reset_photo_state(image_id):
    """Новый файл не наследует распознанный текст и согласие с прошлой фотографии."""
    if st.session_state.get("photo_id") != image_id:
        st.session_state["photo_id"] = image_id
        st.session_state["photo_text"] = ""
        st.session_state["photo_consent"] = False
        st.session_state["photo_warning"] = ""
        st.session_state["photo_recognized"] = False


from flow_view import highlighted_source, highlighted_result, summary_markup, issues_markup, steps_markup, workflow_step


def local_css():
    css = Path(__file__).with_name("streamlit_flow.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def header_settings():
    with st.container(key="topbar"):
        brand, models, settings = st.columns([4.5, 1.8, 1.35], gap="medium", vertical_alignment="center")
        with brand:
            st.html('<div class="brand"><div class="brandmark">Aa</div><div class="brandname">Grammarly AI</div></div>')
        with models:
            model = st.selectbox("Модель проверки", TEXT_MODELS,
                                 index=TEXT_MODELS.index(os.getenv("GIGACHAT_MODEL")) if os.getenv("GIGACHAT_MODEL") in TEXT_MODELS else 0,
                                 label_visibility="collapsed")
        with settings:
            with st.popover("Настройки", use_container_width=True):
                st.caption("Параметры подключения GigaChat")
                api_key = st.text_input("Ключ GigaChat", type="password",
                                        value=os.getenv("GIGACHAT_AUTH_KEY", ""),
                                        help="Ключ авторизации из .env или личного кабинета GigaChat.")
                ocr_default = os.getenv("GIGACHAT_OCR_MODEL", DEFAULT_OCR_MODEL)
                ocr_model = st.selectbox("Распознавание фото", OCR_MODELS,
                                        index=OCR_MODELS.index(ocr_default) if ocr_default in OCR_MODELS else 0)
                max_chars = st.number_input("Максимум символов", min_value=100,
                                             max_value=MAX_TEXT_LENGTH, value=MAX_TEXT_LENGTH)
                st.caption("Для настройки TLS отдельно выполните python download_cert.py. Приложение не запустится.")
        st.html('<div class="header-divider"></div>')
    return api_key.strip(), model, ocr_model, int(max_chars)


def photo_input(llm, ocr_model):
    st.caption("Загрузите фотографию работы. Сверьте распознанный текст перед проверкой.")
    uploaded_file = st.file_uploader("Фото · JPG, PNG до 15 МБ", type=["jpg", "jpeg", "png"],
                                     help="Фото отправляется только после вашего согласия.")
    if uploaded_file is None:
        reset_photo_state(None)
        return "", False
    image_bytes = uploaded_file.getvalue()
    reset_photo_state(hashlib.sha256(image_bytes).hexdigest())
    try:
        validate_image(image_bytes)
    except ValueError as error:
        st.error(str(error))
        return "", False
    st.image(image_bytes, caption="Загруженная фотография", use_column_width=True)
    consent = st.checkbox("Согласен отправить фото в GigaChat. Удалите с фото ФИО и другие личные данные.",
                          key="photo_consent")
    if st.button("Распознать текст", key="recognize_photo", disabled=not (consent and llm),
                 use_container_width=True):
        st.session_state["photo_text"] = ""
        st.session_state["photo_warning"] = ""
        st.session_state["photo_recognized"] = False
        try:
            with st.spinner("GigaChat распознаёт текст на фотографии…"):
                recognized = llm.recognize_image(image_bytes, model=ocr_model)
            st.session_state["photo_text"] = recognized.text
            st.session_state["photo_warning"] = recognized.warning
            st.session_state["photo_recognized"] = True
        except (requests.RequestException, ValueError) as error:
            st.error(error_message(error))
        except Exception:
            st.error("Не удалось распознать фото. Повторите попытку.")
    if st.session_state.get("photo_warning"):
        st.warning(st.session_state["photo_warning"])
    if st.session_state.get("photo_recognized"):
        st.html('<div class="ocr-ready"><span>✓</span> Текст распознан. Сверьте его с фотографией.</div>')
    user_text = st.text_area("Распознанный текст · можно редактировать",
                             key="photo_text", height=150,
                             placeholder="После распознавания здесь появится исходный текст фотографии.")
    if "[неразборчиво]" in user_text.casefold():
        st.warning("Есть неразборчивые фрагменты. Уточните их перед проверкой.")
    return user_text, True


def main():
    local_css()
    api_key, model, ocr_model, max_chars = header_settings()
    llm = GigaChat(api_key, model, os.getenv("GIGACHAT_CA_BUNDLE")) if api_key else None
    heading = st.empty()
    stepper = st.empty()
    left, right = st.columns([.98, 1.02], gap="medium")
    with left:
        with st.container(border=True, key="editor_panel"):
            st.html('<div class="panel-title">Исходная работа</div>')
            input_mode = st.radio("Способ ввода", ["Текст", "Фото"], horizontal=True,
                                  key="input_mode_radio", label_visibility="collapsed")
            valid_photo = False
            if input_mode == "Текст":
                user_text = st.text_area("Введите текст домашнего задания", height=250,
                                         placeholder="Введите или вставьте текст…",
                                         key="input_text", label_visibility="collapsed")
            else:
                user_text, valid_photo = photo_input(llm, ocr_model)

            st.html(f'<div class="editor-footer"><span>Русский язык</span><span>{len(user_text)} / {max_chars} символов</span></div>')
            # Результат связан с точным текстом, режимом и настройками проверки.
            signature = (input_mode, user_text, model, max_chars,
                         hashlib.sha256(api_key.encode()).hexdigest(),
                         st.session_state.get("photo_id") if input_mode == "Фото" else None)
            if st.session_state.get("check_signature") != signature:
                st.session_state.pop("check_result", None)
                st.session_state["check_signature"] = signature
            if st.button("Проверить текст", type="primary", use_container_width=True):
                st.session_state.pop("check_result", None)
                if llm is None:
                    st.error("Введите ключ авторизации GigaChat в настройках.")
                elif not user_text.strip():
                    st.error("Введите текст или сначала распознайте фотографию.")
                elif "[неразборчиво]" in user_text.casefold():
                    st.error("Уточните неразборчивые фрагменты фотографии перед проверкой.")
                elif len(user_text) > max_chars:
                    st.error(f"Слишком длинный текст: максимум {max_chars} символов.")
                else:
                    with st.spinner("Проверяю слова и пунктуацию…"):
                        st.session_state["check_result"] = run_check(user_text, llm)
            result = st.session_state.get("check_result")
            st.caption("Анализ через GigaChat. Оценка ориентировочная.")
            if not api_key:
                st.caption("Ключ GigaChat не указан. Откройте настройки.")
            if result and result.get("failed"):
                st.error(result["summary"])
            elif result and result.get("errors"):
                with st.expander("Исходный текст с отметками"):
                    st.html(highlighted_source(user_text, result["errors"]))

    stage = workflow_step(input_mode, user_text, valid_photo, result)
    heading.html(
        '<div class="pagehead"><h1 class="main-title">' +
        ("Проверка фотографии" if input_mode == "Фото" else "Проверка текста") +
        '</h1><p>' + ("От снимка до результата за три понятных шага." if input_mode == "Фото"
                     else "От исходной работы до исправлений за три шага.") + '</p></div>'
    )
    stepper.html(steps_markup(input_mode, stage))

    with right:
        with st.container(border=True, key="results_panel"):
            st.html('<div class="panel-title">Результат проверки</div>')
            if result and not result.get("failed"):
                corrected = result.get("corrected_text", user_text)
                st.html(summary_markup(result))
                st.html('<div class="section-title">Исправленный текст</div>')
                st.html(highlighted_result(user_text, corrected))
                with st.expander("Скопировать текст"):
                    st.code(corrected, language=None, wrap_lines=True)
                st.html(issues_markup(result))
                for warning in result.get("warnings", []):
                    st.warning(warning)
            else:
                st.html("""
                <div class="empty-state"><div class="empty-icon">✓</div>
                <h3>Здесь появится результат</h3>
                <p>Введите текст или распознайте фотографию, затем запустите проверку.</p>
                <div class="empty-tags"><span>Орфография</span><span>Пунктуация</span><span>Грамматика</span></div>
                </div>""")
    st.html('<div class="app-footer">Grammarly AI · Python + Streamlit + GigaChat</div>')


if __name__ == "__main__":
    main()
