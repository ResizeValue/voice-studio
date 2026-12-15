"""Messages the back end shows (errors, job titles, progress) in the UI language.

The window's own text lives in ui/i18n.js; a new language adds a block here and there.
Worker progress ("loading Qwen base on cuda:0") stays English: it is technical.
"""
from __future__ import annotations

STRINGS = {
    "en": {
        "consent": "Confirm that you have the right to clone this voice.",
        "need_name_file": "A name and a recording file are required.",
        "need_design": "A voice description and a sample text are required.",
        "empty_text": "The text is empty.",
        "row_no_voice": "Line {id}: no voice given.",
        "job_engine": "Engine check: {runtime}",
        "job_transcribe": "Transcribing the recording",
        "job_design": "New voice: {text}",
        "job_generate": "Speech: {text}",
        "job_check": "Word check",
        "job_batch": "Batch “{name}”: {lines} lines × {takes}",
        "p_transcribing": "transcribing",
        "p_starting": "starting the engine",
        "p_candidates": "candidates {a}-{b} of {n}",
        "p_candidates_sub": "candidates of {n}: {p}",
        "p_chunk": "{a}-{b} of {n}",
        "p_check": "word check",
        "job_install": "Installing {n} pack(s)",
        "job_download": "Downloading {names}",
        "update_not_ready": "The update has not finished downloading yet.",
        "unknown_voice": "This engine has no voice {voice}.",
        "nothing_to_download": "Nothing to download: refresh the list.",
        "no_engine": "No speech engine is installed: add a runtime and a model on the Models tab.",
        "preset.clean": "Clean (48 kHz, normalised)",
        "preset.radio_hard": "Radio (hard)",
        "preset.radio_distressed": "Radio (distressed)",
        "rec_no_signal": "The microphone gave no sound. Is it muted (its own mute button)? Check the device and Windows Settings > Privacy > Microphone (allow desktop apps).",
        "job_clean": "Studio processing: {name}",
        "p_denoise": "removing noise",
        "p_studio": "studio processing",
        "p_restore": "AI restoration (about a minute per minute on a GPU)",
        "p_restore_sub": "AI restoration: {p}",
        "p_stage": "studio processing: {stage}",
        "fx_restore": "AI restoration", "fx_highpass": "low cut", "fx_declick": "mouth clicks", "fx_pauses": "pauses", "fx_clarity": "clarity", "fx_eq": "equaliser", "fx_deesser": "de-esser",
        "fx_compressor": "compressor", "fx_warmth": "warmth", "fx_loudness": "loudness", "fx_limiter": "limiter",
    },
    "uk": {
        "consent": "Підтвердіть, що маєте право клонувати цей голос.",
        "need_name_file": "Потрібні назва і файл запису.",
        "need_design": "Потрібні опис голосу і текст для зразка.",
        "empty_text": "Порожній текст.",
        "row_no_voice": "Рядок {id}: не вказано голос.",
        "job_engine": "Перевірка рушія {runtime}",
        "job_transcribe": "Розпізнавання запису",
        "job_design": "Новий голос: {text}",
        "job_generate": "Озвучка: {text}",
        "job_check": "Перевірка тексту",
        "job_batch": "Пакет «{name}»: {lines} рядків × {takes}",
        "p_transcribing": "розпізнаю текст",
        "p_starting": "запускаю рушій",
        "p_candidates": "кандидати {a}-{b} з {n}",
        "p_candidates_sub": "кандидати з {n}: {p}",
        "p_chunk": "{a}-{b} з {n}",
        "p_check": "перевірка тексту",
        "job_install": "Встановлення пакетів: {n}",
        "job_download": "Завантаження: {names}",
        "update_not_ready": "Оновлення ще не завантажилося.",
        "unknown_voice": "У цього рушія немає голосу {voice}.",
        "nothing_to_download": "Нічого завантажувати: оновіть список.",
        "no_engine": "Не встановлено жодного рушія озвучки: додайте рушій і модель у вкладці «Моделі».",
        "preset.clean": "Чистий (48 кГц, нормалізований)",
        "preset.radio_hard": "Радіо (жорстке)",
        "preset.radio_distressed": "Радіо (перебої)",
        "rec_no_signal": "Мікрофон не дав звуку. Може, він вимкнений кнопкою на ньому? Перевірте пристрій і Параметри Windows > Конфіденційність > Мікрофон (дозвольте класичним програмам).",
        "job_clean": "Студійна обробка: {name}",
        "p_denoise": "прибираю шум",
        "p_studio": "студійна обробка",
        "p_restore": "ШІ-реставрація (на відеокарті приблизно хвилина на хвилину запису)",
        "p_restore_sub": "ШІ-реставрація: {p}",
        "p_stage": "студійна обробка: {stage}",
        "fx_restore": "ШІ-реставрація", "fx_highpass": "зріз низів", "fx_declick": "клацання рота", "fx_pauses": "паузи", "fx_clarity": "чіткість", "fx_eq": "еквалайзер", "fx_deesser": "де-есер",
        "fx_compressor": "компресор", "fx_warmth": "теплота", "fx_loudness": "гучність", "fx_limiter": "лімітер",
    },
}
LANGUAGES = {"en": "English", "uk": "Українська"}


class Translator:
    def __init__(self, language: str = "en"):
        self.language = language if language in STRINGS else "en"

    def __call__(self, key: str, **values) -> str:
        text = STRINGS[self.language].get(key) or STRINGS["en"].get(key) or key
        return text.format(**values) if values else text
