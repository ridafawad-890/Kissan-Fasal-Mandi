"""Fetch disease reference pictures from Wikimedia Commons."""

import re

import requests
import streamlit as st

API_URL = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "KissanFasalMandi/1.0 (student project)"}

# key: (search words, caption). Add more diseases here.
DISEASES = {
    "cotton_leaf_curl": ("cotton leaf curl virus", "Cotton leaf curl disease"),
    "wheat_yellow_rust": ("Puccinia striiformis wheat", "Wheat yellow rust"),
    "rice_blb": ("rice bacterial leaf blight", "Rice bacterial leaf blight"),
}


def _find_image(search_words: str):
    params = {
        "action": "query", "format": "json",
        "generator": "search", "gsrnamespace": 6, "gsrlimit": 1,
        "gsrsearch": f"{search_words} filetype:bitmap",
        "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 800,
    }
    data = requests.get(API_URL, params=params, headers=HEADERS, timeout=15).json()
    for page in data.get("query", {}).get("pages", {}).values():
        return page["imageinfo"][0]
    return None


@st.cache_data(ttl=3600, show_spinner="Loading disease pictures...")
def fetch_disease_images() -> dict:
    """Download one picture per disease. Failed ones are skipped."""
    media = {}
    for key, (words, caption) in DISEASES.items():
        try:
            info = _find_image(words)
            if not info:
                continue
            response = requests.get(info["thumburl"], headers=HEADERS, timeout=20)
            response.raise_for_status()
            path = f"/tmp/{key}.jpg"
            with open(path, "wb") as f:
                f.write(response.content)

            meta = info.get("extmetadata", {})
            author = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "Unknown"))
            licence = meta.get("LicenseShortName", {}).get("value", "see source")
            credit = f"{author.strip()}, {licence}, {info['descriptionurl']}"
            media[key] = {"path": path, "caption": f"{caption}. Photo: {credit}"}
        except Exception as error:
            print(f"Image fetch failed for {key}: {type(error).__name__}")
    return media
