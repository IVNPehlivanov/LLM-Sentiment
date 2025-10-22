
from typing import List, Optional, Tuple
import re

try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
except Exception:
    _nlp = None


def extract_aspects(text: str) -> List[str]:
    """
    Automatically extract aspect terms using spaCy noun phrases.
    Adapts to any domain
    """
    aspects = set()

    if _nlp:
        doc = _nlp(text)
        for chunk in doc.noun_chunks:
            noun_phrase = chunk.text.lower().strip()
            aspects.add(noun_phrase)
        for token in doc:
            if token.pos_ in ("NOUN", "PROPN"):
                aspects.add(token.lemma_.lower())
    else:
        tokens = re.findall(r"\b\w+\b", text.lower())
        aspects.update(tokens)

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
