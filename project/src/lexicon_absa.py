from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any
import spacy as sp
from spacy.language import Language
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

@dataclass
class AspectSentiment: #small struct for one aspect, sentiment, confidence and text span
    aspect: str
    sentiment: str                 # "positive" | "negative" | "neutral"
    confidence: float              # 0.0 – 1.0
    text_span: Optional[Tuple[int, int]] = None  # (start_char, end_char) in the original text

class LexiconABSA: #class that wraps the whole pipeline into a single .analyze(text) method

    def __init__(self, model: str = "en_core_web_sm") -> None: #en_core_web_sm = small spacy model can be changed to md (medium)
        # Load spaCy pipeline for tokenization, POS, dependencies. NER disabled (we don't need entities).

        self.nlp: Language = sp.load(model, disable=["ner"]) # ner is disabled  because named entities aren’t needed for ABSA here, and disabling speeds up parsing.

        # VADER is a robust, domain-agnostic sentiment lexicon with a convenient "compound" score.
        self.sid = SentimentIntensityAnalyzer()
        #rule-based tool optimized for social media text.
        # It uses a lexicon of sentiment scores, adjusted for negations,
        # emojis, and intensifiers (“very happy”)

        # Simple intensifier/diminisher weights (can be expanded later).
        self.intensity: Dict[str, float] = {
            "very": 1.5, "extremely": 1.8, "really": 1.3, "so": 1.2, "incredibly": 2.0,
            "slightly": 0.7, "somewhat": 0.8, "barely": 0.5, "hardly": 0.5, "quite": 1.1,
            "dropping": -2.0, "laggy": -1.5, "buggy": -2.0
        }
        #Vader already handles some of the sentiment words however we can add more in this dictionary

        # Avoid super-generic aspects that don't help any user ("thing", "everything", etc.).
        self.aspect_stop = {"thing", "stuff", "everything", "nothing", "something"}

    # --- confidence mapping: simple and transparent ---
    @staticmethod
    def confidence_from_mean(mean: float) -> float:
        """Baseline: confidence is proportional to polarity strength."""
        return min(1.0, abs(mean))

    def analyze(self, text: str) -> List[AspectSentiment]:
        doc = self.nlp(text)  # spaCy doc: tokens, POS tags, dependency tree, sentences

        # For each aspect we will collect a list of sentiment scores to aggregate later.
        # we need to store their scores because in 1 text we can have multiple sentiments for a certain aspect
        # life is good but sometimes life is shit for example. aspect = life, sentiment neutral ?
        per_aspect_scores: Dict[str, List[float]] = {}
        # Keep one representative character span per aspect (first occurrence is enough).
        per_aspect_spans: Dict[str, Tuple[int, int]] = {}

        # 1) Candidate aspects = noun chunks (robust heuristic for "things" being talked about).
        for chunk in doc.noun_chunks:
            head = chunk.root                      # head token of the noun phrase (e.g., "pizza" in "the delicious pizza")
            aspect_lemma = head.lemma_.lower()     # lemmatize ("pizzas" -> "pizza") to merge variants

            # Skip weak/over-generic aspects and pronouns ("it", "they")
            if aspect_lemma in self.aspect_stop or head.pos_ == "PRON":
                continue

            opinions = []

            # 2a) Adjectives directly modifying the noun: "delicious pizza"
            opinions += [
                child for child in head.children
                if child.dep_ == "amod" and child.pos_ == "ADJ"
            ]

            # 2b) Adjectival complements with copula: "pizza is delicious"
            for tok in head.sent:  # scan tokens in the same sentence only (locality assumption)
                if tok.dep_ == "acomp" and tok.head.lemma_ == "be":
                    # Is our noun the subject of that copular construction?
                    if any(c.dep_ in {"nsubj", "nsubjpass"} and c == head for c in tok.head.children):
                        opinions.append(tok)

            # 2c) Verbs related to the noun as subject/object: "service was terrible", "waiter ruined dinner"
            for tok in head.sent:
                if tok.pos_ == "VERB":
                    # if the VERB has our noun as subject/object, it's likely expressing an opinion about it
                    is_related = any(
                        c == head and c.dep_ in {"nsubj", "nsubjpass", "dobj", "obj"}
                        for c in tok.children
                    )
                    if is_related:
                        opinions.append(tok)

            if not opinions:
                # if we found no opinion words tied to this aspect, skip it for now
                continue

            # 3) Build a single "opinion phrase" with intensifiers; detect negation.
            phrase_tokens = []
            negated = False
            intensity_factor = 1.0

            for op in opinions:
                phrase_tokens.append(op)

                # Include adverbial modifiers like "very", "slightly" attached to the opinion token
                for adv in op.children:
                    if adv.dep_ == "advmod" and adv.pos_ == "ADV":
                        phrase_tokens.append(adv)
                        intensity_factor *= self.intensity.get(adv.lemma_.lower(), 1.0)
                    if adv.dep_ == "neg":  # direct negation child (e.g., "not good")
                        negated = True

                # Handle negation that sits on the parent or sibling, e.g., "is not great"
                if op.head.dep_ == "neg":
                    negated = True
                for sib in op.head.children:
                    if sib.dep_ == "neg":
                        negated = True

            # Deduplicate tokens while preserving order (using character offsets)
            seen = set()
            phrase = " ".join(
                t.text for t in phrase_tokens
                if not (t.idx in seen or seen.add(t.idx))
            )

            # VADER yields a "compound" score in [-1,1]. We adjust for intensity and negation.
            score = self.sid.polarity_scores(phrase)["compound"]
            score *= intensity_factor
            score = max(min(score, 1.0), -1.0)  # clamp to [-1, 1] after scaling
            if negated:
                score *= -1.0

            per_aspect_scores.setdefault(aspect_lemma, []).append(score)
            per_aspect_spans.setdefault(aspect_lemma, (chunk.start_char, chunk.end_char))

        # 4) Aggregate multiple opinion scores per aspect -> final label + confidence
        results: List[AspectSentiment] = []
        for asp, scores in per_aspect_scores.items():
            mean = sum(scores) / len(scores)

            # Use small dead-zone around 0 for "neutral" (VADER uses 0.05 thresholds commonly).
            if mean > 0.05:
                label = "positive"
            elif mean < -0.05:
                label = "negative"
            else:
                label = "neutral"

            confidence = self.confidence_from_mean(mean)

            results.append(AspectSentiment(
                aspect=asp,
                sentiment=label,
                confidence=confidence,
                text_span=per_aspect_spans.get(asp),
            ))

        return results
        # --- debug analyzer (returns results + explanations dict) ---

    def analyze_with_explanations(self, text: str):

        doc = self.nlp(text)
        per_aspect_scores: Dict[str, List[float]] = {}
        per_aspect_spans: Dict[str, Tuple[int, int]] = {}
        per_aspect_debug: Dict[str, Dict[str, Any]] = {}

        for chunk in doc.noun_chunks:
            head = chunk.root
            aspect_lemma = head.lemma_.lower()
            if aspect_lemma in self.aspect_stop or head.pos_ == "PRON":
                continue

            opinions = []
            opinions += [child for child in head.children if child.dep_ == "amod" and child.pos_ == "ADJ"]

            for tok in head.sent:
                if tok.dep_ == "acomp" and tok.head.lemma_ == "be":
                    if any(c.dep_ in {"nsubj", "nsubjpass"} and c == head for c in tok.head.children):
                        opinions.append(tok)

            for tok in head.sent:
                if tok.pos_ == "VERB":
                    if any(c == head and c.dep_ in {"nsubj", "nsubjpass", "dobj", "obj"} for c in tok.children):
                        opinions.append(tok)

            if not opinions:
                continue

            phrase_tokens = []
            negated = False
            intensity_factor = 1.0
            advmods = []

            for op in opinions:
                phrase_tokens.append(op)
                for adv in op.children:
                    if adv.dep_ == "advmod" and adv.pos_ == "ADV":
                        phrase_tokens.append(adv)
                        advmods.append(adv.text)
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

            raw = self.sid.polarity_scores(phrase)["compound"]
            adjusted = max(min(raw * intensity_factor, 1.0), -1.0)
            if negated:
                adjusted *= -1.0

            per_aspect_scores.setdefault(aspect_lemma, []).append(adjusted)
            per_aspect_spans.setdefault(aspect_lemma, (chunk.start_char, chunk.end_char))

            dbg = per_aspect_debug.setdefault(aspect_lemma, {
                "occurrences": 0,
                "opinion_tokens": [],
                "advmods_seen": [],
                "phrases": [],
                "raw_scores": [],
                "intensity_factors": [],
                "negated_flags": [],
            })
            dbg["occurrences"] += 1
            dbg["opinion_tokens"].append([op.text for op in opinions])
            dbg["advmods_seen"].append(advmods)
            dbg["phrases"].append(phrase)
            dbg["raw_scores"].append(raw)
            dbg["intensity_factors"].append(intensity_factor)
            dbg["negated_flags"].append(negated)

        results: List[AspectSentiment] = []
        explanations: Dict[str, Dict[str, Any]] = {}
        for asp, scores in per_aspect_scores.items():
            mean = sum(scores) / len(scores)
            if mean > 0.05:
                label = "positive"
            elif mean < -0.05:
                label = "negative"
            else:
                label = "neutral"

            confidence = self.confidence_from_mean(mean)

            results.append(AspectSentiment(
                aspect=asp,
                sentiment=label,
                confidence=confidence,
                text_span=per_aspect_spans.get(asp),
            ))
            explanations[asp] = {
                "scores": scores,
                "mean_score": mean,
                "label": label,
                "confidence": confidence,
                "evidence": per_aspect_debug[asp],
            }

        return results, explanations


analyzer = LexiconABSA()
texts = [
    "The pizza was delicious but the service was terrible.",
    "Battery life is very good, though the camera is slightly disappointing.",
    "Room was clean, but the wifi kept dropping and the staff were not helpful."]
for t in texts:
    print(t)
    print(analyzer.analyze(t), "\n")

text2 = "Room was clean, but the wifi kept dropping and the staff were not helpful."
results, why = analyzer.analyze_with_explanations(text2)
print(why)


