"""Configuration for Kissan Fasal & Mandi RAG (Google Colab + Google Drive)."""

import os


def get_groq_api_key() -> str:
    """Return the Groq API key from the environment or Colab Secrets."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    try:
        from google.colab import userdata
        val = userdata.get("GROQ_API_KEY")
        if val and val.strip():
            return val.strip()
    except Exception:
        # Not in Colab, secret missing, or notebook access not granted
        pass

    raise RuntimeError(
        "GROQ_API_KEY not found. Add it in Colab Secrets (left sidebar key icon)."
    )
