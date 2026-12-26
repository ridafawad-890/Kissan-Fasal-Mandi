"""Configuration for Kissan Fasal & Mandi RAG."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _read_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name) or "").strip()
    except Exception:
        return ""


def get_groq_api_key() -> str:
    key = _read_setting("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not found. Add it in the app's Secrets.")
    return key


DATA_DIR = str(BASE_DIR / "data")
VECTORSTORE_DIR = str(BASE_DIR / "vectorstore")
MEDIA_DIR = str(BASE_DIR / "disease_images")
MEDIA_MAP_PATH = str(BASE_DIR / "disease_images" / "media_map.json")

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = _read_setting("GROQ_LLM_MODEL") or "openai/gpt-oss-120b"
FALLBACK_LLM_MODEL = "openai/gpt-oss-20b"
WHISPER_MODEL = "whisper-large-v3"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
TOP_K = 4

LANGUAGE_CONFIG = {
    "Urdu": {
        "whisper_code": "ur",
        "tts_voice": "ur-PK-UzmaNeural",
        "direction": "rtl",
        "ui_title": "کسان فصل اور منڈی معاون",
        "ui_subtitle": "فصلوں، بیماریوں اور منڈی کے بارے میں سوال پوچھیں",
        "ask_prompt": "اپنا سوال یہاں لکھیں...",
        "voice_prompt": "یا اپنا سوال بول کر ریکارڈ کریں",
        "reply_label": "جواب",
        "no_context_msg": "معذرت، دستیاب معلومات میں اس سوال کا جواب موجود نہیں۔",
        "sources_header": "حوالہ جات",
        "clear_btn": "گفتگو صاف کریں",
    },
    "Pashto": {
        "whisper_code": "ps",
        "tts_voice": "ps-AF-LatifaNeural",
        "direction": "rtl",
        "ui_title": "د کروندګر د فصل او منډۍ مرستیال",
        "ui_subtitle": "د فصلونو، ناروغیو او منډۍ په اړه پوښتنه وکړئ",
        "ask_prompt": "خپله پوښتنه دلته ولیکئ...",
        "voice_prompt": "یا خپله پوښتنه په غږ ثبت کړئ",
        "reply_label": "ځواب",
        "no_context_msg": "بخښنه غواړو، په شته معلوماتو کې د دې پوښتنې ځواب نشته.",
        "sources_header": "سرچینې",
        "clear_btn": "خبرې پاکې کړئ",
    },
    "English": {
        "whisper_code": "en",
        "tts_voice": "en-IN-NeerjaNeural",
        "direction": "ltr",
        "ui_title": "Kissan Fasal & Mandi Assistant",
        "ui_subtitle": "Ask about crops, diseases and mandi information",
        "ask_prompt": "Type your question here...",
        "voice_prompt": "Or record your question by voice",
        "reply_label": "Answer",
        "no_context_msg": "Sorry, the available documents do not contain an answer to this question.",
        "sources_header": "Sources",
        "clear_btn": "Clear chat",
    },
}
