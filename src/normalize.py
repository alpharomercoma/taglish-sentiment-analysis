"""Shared text normalizer.

Every dataset goes through normalize() at preparation time, and predict.py
applies the same function at inference time. FiReCS ships pre-normalized
(lowercased, punctuation stripped), so normalizing all sources to that style
keeps the corpus consistent and prevents the model from learning
source-style shortcuts (e.g. "has punctuation" => English tweet).
"""

import html
import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    # letters/digits/whitespace survive; punctuation, emoji, symbols -> space
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return _WS_RE.sub(" ", text).strip()
