"""Speech-to-text (Groq Whisper) and text-to-speech (edge-tts)."""

import asyncio
import io
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import edge_tts
from groq import Groq

import config


@lru_cache(maxsize=1)
def _get_client() -> Groq:
    """Create the Groq client on first use."""
    return Groq(api_key=config.get_groq_api_key(), timeout=60)


def transcribe_voice(audio_input, language: str) -> str:
    """Transcribe audio from st.audio_input(). Returns "" on failure."""
    if audio_input is None:
        return ""

    try:
        # getvalue() reads everything, even if the buffer was read before
        if hasattr(audio_input, "getvalue"):
            data = audio_input.getvalue()
        else:
            data = audio_input.read()
        if not data:
            return ""

        buf = io.BytesIO(data)
        buf.name = "farmer_voice.wav"

        result = _get_client().audio.transcriptions.create(
            file=buf,
            model=config.WHISPER_MODEL,
            language=config.LANGUAGE_CONFIG[language]["whisper_code"],
            response_format="text",
        )
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return (text or "").strip()
    except Exception as error:
        # Log only the error type: no keys, headers or response bodies
        print(f"⚠️ Transcription failed ({type(error).__name__}).")
        return ""


def _clean_for_speech(text: str) -> str:
    """Strip tags, markdown, bullets and URLs so speech sounds natural."""
    if not text:
        return ""
    text = re.sub(r"\[\[\s*IMAGE\s*:[^\]]*\]\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]*\)", r"\1", text)  # links
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)                      # URLs
    text = re.sub(r"(?m)^\s*(?:[-*+•▪◦]|\d+[.)])\s+", "", text)              # bullets
    text = re.sub(r"(?m)^[\s|:-]+$", " ", text)                              # table rules
    text = re.sub(r"[#*`]+", "", text)
    text = re.sub(r"[_|]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


async def _synthesize(text: str, voice: str, path: str) -> None:
    await edge_tts.Communicate(text, voice=voice).save(path)


def _run_async(coro_factory) -> None:
    """Run a coroutine, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro_factory())
        return
    # A loop is running in this thread, so use a separate thread
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: asyncio.run(coro_factory())).result()


def text_to_speech(text: str, language: str) -> bytes:
    """Return MP3 bytes for the text, or b"" on failure."""
    clean_text = _clean_for_speech(text)
    if not clean_text:
        return b""

    path = None
    try:
        voice = config.LANGUAGE_CONFIG[language]["tts_voice"]
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name

        _run_async(lambda: _synthesize(clean_text, voice, path))

        with open(path, "rb") as f:
            return f.read()
    except Exception as error:
        print(f"⚠️ Text-to-speech failed ({type(error).__name__}).")
        return b""
    finally:
        if path and os.path.exists(path):
            os.remove(path)
