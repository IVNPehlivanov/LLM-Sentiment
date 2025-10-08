#----------------IMPLEMENTATION 2 HELPER FUNCTIONS----------------#
from typing import List, Optional, Tuple
import re

try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
except Exception:
    _nlp = None


def extract_aspects(text: str) -> List[str]:
    """
    Extract candidate aspect terms dynamically using spaCy nouns
    and fall back to a keyword-based list if spaCy is unavailable.
    """
    aspects = set()

    # --- spaCy-based noun extraction ---
    if _nlp:
        doc = _nlp(text)
        for token in doc:
            if token.pos_ in ("NOUN", "PROPN"):
                aspects.add(token.text.lower())
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) > 1:
                aspects.add(chunk.text.lower())

    # --- Fallback / domain keywords ---
    if not aspects:
        common_aspects = [
            "pizza", "service", "food", "staff", "price", "delivery",
            "quality", "battery", "camera", "room", "wifi", "experience", "support"
        ]
        tokens = re.findall(r"\b\w+\b", text.lower())
        aspects.update(a for a in common_aspects if a in tokens)

    return list(aspects)


def find_aspect_span(text: str, aspect: str) -> Optional[Tuple[int, int]]:
    """
    Find the start and end character indices of the aspect in the text.
    Returns None if not found.
    """
    start = text.lower().find(aspect.lower())
    if start == -1:
        return None
    end = start + len(aspect)
    return (start, end)
