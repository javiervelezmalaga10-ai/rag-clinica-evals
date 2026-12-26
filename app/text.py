"""Small text helpers shared by retrieval and evaluation."""

import re
import unicodedata

STOPWORDS = set(
    [
        "a",
        "al",
        "algo",
        "con",
        "de",
        "del",
        "el",
        "en",
        "es",
        "esta",
        "este",
        "hay",
        "la",
        "las",
        "lo",
        "los",
        "me",
        "mi",
        "para",
        "pero",
        "por",
        "que",
        "se",
        "si",
        "sin",
        "su",
        "sus",
        "te",
        "tu",
        "un",
        "una",
        "uno",
        "y",
        "o",
        "como",
        "cual",
        "cuanto",
        "cuando",
        "donde",
        "puedo",
        "puede",
        "tengo",
        "tiene",
        "teneis",
        "tienen",
        "hacer",
        "hago",
        "os",
        "le",
        "les",
        "mas",
        "muy",
        "ya",
    ]
)


def normalize(text: str) -> str:
    """Lowercase and strip accents so 'Extracción' matches 'extraccion'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text)) if t not in STOPWORDS]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", normalize(text)).strip("-")
