from typing import List, Tuple, Dict, Any
import spacy as sp
from spacy.language import Language
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from .base import AspectSentiment, ABSAAnalyzer


class LexiconABSA(ABSAAnalyzer):
    """
    Lexicon-based Aspect-Based Sentiment Analysis using spaCy and VADER.
    Aspect → Opinion direction.
    """

    def __init__(self, model: str = "en_core_web_sm") -> None:
        # Load spaCy model
        self.nlp: Language = sp.load(model, disable=["ner"])

        # Sentiment analyzer
        self.sid = SentimentIntensityAnalyzer()

        # Patch missing sentiment words
        self.sid.lexicon.update({
            "drop": -2.0, "dropping": -2.0, "dropped": -2.0, "drops": -2.0,
            "laggy": -1.5, "buggy": -2.0, "disconnecting": -2.0,
            "crash": -2.5, "crashed": -2.5, "freezing": -2.0
        })

        # Intensifiers
        self.intensity: Dict[str, float] = {
            "very": 1.5, "extremely": 1.8, "really": 1.3,
            "so": 1.2, "incredibly": 2.0, "slightly": 0.7,
            "somewhat": 0.8, "barely": 0.5, "hardly": 0.5, "quite": 1.1,
        }

        self.aspect_stop = {"thing", "stuff", "everything", "nothing", "something"}

    @staticmethod
    def confidence_from_mean(mean: float) -> float:
        """Simple: proportional to sentiment magnitude."""
        return min(1.0, abs(mean))

    def analyze(self, text: str) -> List[AspectSentiment]:
        doc = self.nlp(text)
        per_aspect_scores: Dict[str, List[float]] = {}
        per_aspect_spans: Dict[str, Tuple[int, int]] = {}

        for chunk in doc.noun_chunks:
            head = chunk.root
            aspect = head.lemma_.lower()
            if aspect in self.aspect_stop or head.pos_ == "PRON":
                continue

            opinions = []

            opinions += [c for c in head.children if c.dep_ == "amod" and c.pos_ == "ADJ"]

            for tok in head.sent:
                if tok.dep_ == "acomp" and tok.head.lemma_ == "be":
                    if any(c.dep_ in {"nsubj", "nsubjpass"} and c == head for c in tok.head.children):
                        opinions.append(tok)

            for tok in head.sent:
                if tok.pos_ == "VERB":
                    if any(c == head and c.dep_ in {"nsubj", "nsubjpass", "dobj", "obj"} for c in tok.children):
                        opinions.append(tok)

                    if tok.dep_ == "xcomp" and tok.head.pos_ == "VERB":
                        if any(c == head and c.dep_ in {"nsubj", "nsubjpass"} for c in tok.head.children):
                            opinions.append(tok)

            if not opinions:
                for tok in head.sent:
                    if tok.lemma_.lower() in self.sid.lexicon and abs(tok.i - head.i) <= 3:
                        opinions.append(tok)

            if not opinions:
                continue

            # (5) build opinion phrase, handle negations/intensifiers
            phrase_tokens = []
            negated = False
            intensity_factor = 1.0

            for op in opinions:
                phrase_tokens.append(op)
                for adv in op.children:
                    if adv.dep_ == "advmod" and adv.pos_ == "ADV":
                        phrase_tokens.append(adv)
                        intensity_factor *= self.intensity.get(adv.lemma_.lower(), 1.0)
                    if adv.dep_ == "neg":
                        negated = True
                if op.head.dep_ == "neg":
                    negated = True
                for sib in op.head.children:
                    if sib.dep_ == "neg":
                        negated = True

            seen = set()
            phrase = " ".join(t.text for t in phrase_tokens if not (t.idx in seen or seen.add(t.idx)))

            score = self.sid.polarity_scores(phrase)["compound"]
            score *= intensity_factor
            score = max(min(score, 1.0), -1.0)
            if negated:
                score *= -1.0

            per_aspect_scores.setdefault(aspect, []).append(score)
            per_aspect_spans.setdefault(aspect, (chunk.start_char, chunk.end_char))

        # (6) aggregate results per aspect
        results = []
        for asp, scores in per_aspect_scores.items():
            mean = sum(scores) / len(scores)
            label = "positive" if mean > 0.05 else "negative" if mean < -0.05 else "neutral"
            conf = self.confidence_from_mean(mean)
            results.append(
                AspectSentiment(
                    aspect=asp,
                    sentiment=label,
                    confidence=conf,
                    text_span=per_aspect_spans.get(asp),
                )
            )

        return results
