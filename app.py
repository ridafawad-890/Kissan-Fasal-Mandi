"""Kissan Fasal & Mandi RAG - Streamlit app.

Run with: streamlit run app.py --theme.base light
"""

import hashlib
import html
import json
import os

import streamlit as st

import config
import generator
import images
import retriever
import voice

st.set_page_config(page_title="Kissan Fasal & Mandi", page_icon="🌾", layout="centered")

LANGUAGES = ["Urdu", "Pashto", "English"]
REPLY_FORMATS = ["Both (Text + Voice)", "Text Only", "Voice Note Only"]

SAMPLE_PROMPTS = {
    "Urdu": {
        "🌾 Wheat Yellow Rust": "گندم میں پیلی کنگی کی علامات اور علاج کیا ہے؟",
        "🍚 Rice BLB": "دھان کے بیکٹیریائی پتہ جھلساؤ (BLB) کی علامات اور تدارک کیا ہے؟",
        "🌿 Cotton Leaf Curl": "کپاس کے پتہ مروڑ وائرس سے بچاؤ کیسے کریں؟",
        "💰 Fertilizer / Mandi": "متوازن کھاد کے استعمال اور منڈی میں فصل بیچنے کے بارے میں مشورہ دیں۔",
    },
    "Pashto": {
        "🌾 Wheat Yellow Rust": "د غنمو د ژیړ زنګ نښې او درملنه څه ده؟",
        "🍚 Rice BLB": "د وریجو د پاڼو د باکتریایي سوځېدنې (BLB) نښې او مخنیوی څه دی؟",
        "🌿 Cotton Leaf Curl": "د پنبې د پاڼو د تاوېدو له ناروغۍ څخه څنګه مخنیوی وکړو؟",
        "💰 Fertilizer / Mandi": "د متوازنې سرې او په منډۍ کې د فصل د پلور په اړه مشوره راکړئ.",
    },
    "English": {
        "🌾 Wheat Yellow Rust": "What are the symptoms and treatment of yellow rust in wheat?",
        "🍚 Rice BLB": "How do I identify and manage bacterial leaf blight (BLB) in rice?",
        "🌿 Cotton Leaf Curl": "How can I prevent cotton leaf curl virus?",
        "💰 Fertilizer / Mandi": "Give me advice on balanced fertilizer use and selling crops in the mandi.",
    },
}


# ---------------- Helpers ----------------
def init_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_audio_digest", None)
    st.session_state.setdefault("audio_widget_id", 0)
    st.session_state.setdefault("pending_query", None)


def clear_chat():
    st.session_state.messages = []
    st.session_state.last_audio_digest = None
    st.session_state.pending_query = None
    # A new widget key removes the old recording, so it is not processed again
    st.session_state.audio_widget_id += 1


def queue_prompt(prompt):
    st.session_state.pending_query = prompt


def has_api_key():
    try:
        config.get_groq_api_key()
        return True
    except Exception:
        return False


def load_media_map():
    """Return {key: {"path": ..., "caption": ...}} for images that exist."""
    if not os.path.isfile(config.MEDIA_MAP_PATH):
        return {}
    try:
        with open(config.MEDIA_MAP_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("top level must be an object")
    except (OSError, ValueError):
        st.sidebar.warning("media_map.json could not be read. Images are disabled.")
        return {}

    media = {}
    for key, entry in raw.items():
        if isinstance(entry, str):
            entry = {"image_path": entry}
        if not isinstance(entry, dict):
            continue
        path = entry.get("image_path")
        if not isinstance(path, str) or not path:
            continue
        if not os.path.isabs(path):
            path = os.path.join(config.MEDIA_DIR, path)
        if os.path.isfile(path):
            media[key] = {"path": path, "caption": entry.get("caption", key)}
    return media


def pick_caption(caption, language):
    """Captions may be a string or a {language: text} object."""
    if isinstance(caption, dict):
        return str(caption.get(language) or caption.get("English") or "")
    return str(caption)


def apply_theme(direction):
    align = "right" if direction == "rtl" else "left"
    font = ("'Noto Nastaliq Urdu', 'Noto Naskh Arabic', serif"
            if direction == "rtl" else "'Mukta', sans-serif")
    leading = "2.1" if direction == "rtl" else "1.6"

    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Mukta:wght@400;600;800&family=Noto+Naskh+Arabic:wght@400;700&family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');

.stApp { background: #F4F9F4; color: #1B4332; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 820px; padding-top: 3.5rem; }

/* Header: compact, with ploughed-field stripes */
.kissan-header {
    background: #1B4332; border-radius: 18px;
    padding: 1.6rem 1.8rem 2.4rem; margin-bottom: 1.4rem;
    position: relative; overflow: hidden;
}
.kissan-header::after {
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 14px;
    background: repeating-linear-gradient(115deg, #D4A373 0 14px, #2D6A4F 14px 28px);
}
.kissan-header h1 { color: #FFFFFF; font-size: 2rem; font-weight: 800; padding: 0; margin: 0; }
.kissan-header p { color: #E9D8C3; font-size: 1.05rem; margin: .3rem 0 0; }

/* Chat */
div[data-testid="stChatMessage"] {
    background: #FFFFFF; border: 1px solid #DCE9DF; border-radius: 16px; padding: 1rem 1.2rem;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
div[data-testid="stChatMessage"][aria-label*="user"] {
    background: #E3F0E6; border-color: #C9DFCF;
}
div[data-testid="stExpander"] { background: #FFFFFF; border-radius: 12px; }

/* Inputs */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: #F4F9F4; }
[data-testid="stChatInput"] > div {
    background: #FFFFFF; border: 2px solid #2D6A4F; border-radius: 28px;
}
[data-testid="stAudioInput"] > div { background: #FFFFFF; border-radius: 14px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #1B4332; }
section[data-testid="stSidebar"] :is(h1, h2, h3, label, p) { color: #FFFFFF; }
section[data-testid="stSidebar"] div[data-baseweb="select"] * { color: #1B4332; }
section[data-testid="stSidebar"] :is(.stButton, .stButton > button) { width: 100%; }
.stButton > button {
    background: #2D6A4F; border: 1px solid #3F7F62; border-radius: 12px;
    padding: .55rem .9rem;
}
.stButton > button:hover { background: #D4A373; border-color: #D4A373; }
.stButton > button p { color: #FFFFFF !important; font-weight: 600; }
.stButton > button:hover p { color: #1B4332 !important; }

/* Language direction and font */
section[data-testid="stMain"] :is([data-testid="stMarkdownContainer"], label, textarea, .kissan-header),
section[data-testid="stSidebar"] :is([data-testid="stMarkdownContainer"], label) {
    direction: __DIR__; text-align: __ALIGN__;
}
.stApp :is(h1, h2, h3, p, li, label, textarea) {
    font-family: __FONT__; line-height: __LEADING__;
}

@media (max-width: 640px) {
    .kissan-header { padding: 1.1rem 1.1rem 1.9rem; }
    .kissan-header h1 { font-size: 1.45rem; }
}
</style>
"""
    for token, value in {"__DIR__": direction, "__ALIGN__": align,
                         "__FONT__": font, "__LEADING__": leading}.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)


def build_answer(query, language, reply_format, media_map):
    """Run retrieval, generation and speech. Returns an assistant message."""
    wants_voice = reply_format != "Text Only"
    message = {"role": "assistant", "text": "", "show_text": True,
               "audio": b"", "image": None, "sources": []}

    try:
        docs = retriever.retrieve_context(query)
    except FileNotFoundError as error:
        message["text"] = f"⚠️ {error}"
        return message
    except Exception as error:
        message["text"] = f"⚠️ Search failed ({type(error).__name__})."
        return message

    text, image_key = generator.generate_answer(
        query, docs, language,
        voice_output=wants_voice,
        available_media_keys=list(media_map),
    )
    message["text"] = text
    if text.startswith("⚠️"):
        return message

    if text != config.LANGUAGE_CONFIG[language]["no_context_msg"]:
        message["sources"] = docs
    if image_key in media_map:
        entry = media_map[image_key]
        message["image"] = (entry["path"], pick_caption(entry["caption"], language))

    if wants_voice:
        message["audio"] = voice.text_to_speech(text, language)
        if not message["audio"]:
            st.warning("Voice could not be generated, so the text is shown.")
        # Voice Note Only hides the text, unless speech failed
        message["show_text"] = reply_format != "Voice Note Only" or not message["audio"]

    return message


def render_message(message, strings):
    avatar = "🧑‍🌾" if message["role"] == "user" else "🌾"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "user":
            st.markdown(message["text"])
            return

        if message["show_text"]:
            st.markdown(f"**{strings['reply_label']}**")
            st.markdown(message["text"])
        if message["audio"]:
            st.audio(message["audio"], format="audio/mp3")

        if message["image"] and os.path.isfile(message["image"][0]):
            path, caption = message["image"]
            try:
                st.image(path, caption=caption, use_container_width=True)
            except TypeError:  # newer Streamlit versions
                st.image(path, caption=caption, width="stretch")
            st.info("Reference comparison guide only, not a confirmed diagnosis. "
                    "Check with your local agriculture officer.")

        if message["sources"]:
            with st.expander(strings["sources_header"]):
                for doc in message["sources"]:
                    excerpt = " ".join(doc["content"].split())[:220]
                    st.markdown(f"**{doc['source']}** | Page {doc['page']}")
                    st.text(excerpt + "...")


# ---------------- App ----------------
init_state()

with st.sidebar:
    st.header("🌾 Kissan Settings")
    language = st.selectbox("Language", LANGUAGES)
    reply_format = st.radio("Reply Format", REPLY_FORMATS)
    strings = config.LANGUAGE_CONFIG[language]

    st.subheader("Sample Questions")
    for label, prompt in SAMPLE_PROMPTS[language].items():
        st.button(label, on_click=queue_prompt, args=(prompt,), key=f"sample_{label}")

    st.divider()
    st.button(strings["clear_btn"], on_click=clear_chat, key="clear_chat")

apply_theme(strings["direction"])
st.markdown(
    f'<div class="kissan-header"><h1>{html.escape(strings["ui_title"])}</h1>'
    f'<p>{html.escape(strings["ui_subtitle"])}</p></div>',
    unsafe_allow_html=True,
)

key_ready = has_api_key()
if not key_ready:
    st.warning("GROQ_API_KEY is missing. Add it in Colab Secrets (key icon in the "
               "left sidebar) and pass it to the app as an environment variable.")

media_map = {**images.fetch_disease_images(), **load_media_map()}
chat_area = st.container()

audio = st.audio_input(
    strings["voice_prompt"], key=f"audio_{st.session_state.audio_widget_id}"
)
typed = st.chat_input(strings["ask_prompt"])

query = typed or st.session_state.pending_query
st.session_state.pending_query = None

if audio is not None and key_ready:
    digest = hashlib.sha256(audio.getvalue()).hexdigest()
    if digest != st.session_state.last_audio_digest:
        st.session_state.last_audio_digest = digest
        if not query:
            with st.spinner("Listening..."):
                query = voice.transcribe_voice(audio, language)
            if not query:
                st.warning("Could not understand the recording. Please try again.")

if query and query.strip() and key_ready:
    with st.spinner("Preparing your answer..."):
        answer = build_answer(query.strip(), language, reply_format, media_map)
    st.session_state.messages.append({"role": "user", "text": query.strip()})
    st.session_state.messages.append(answer)

with chat_area:
    for item in st.session_state.messages:
        render_message(item, strings)
