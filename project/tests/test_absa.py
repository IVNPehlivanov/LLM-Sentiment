#----------------IMPLEMENTATION 2 TESTS----------------#
import pytest

from src.transformer_absa import ML_ABSA
from src.base import AspectSentiment
from src.utils import extract_aspects


#Confirms AspectSentiment dataclass stores data correctly
def test_aspect_sentiment_fields():
    asp = AspectSentiment(aspect="pizza", sentiment="positive", confidence=0.9, text_span=(4, 9))
    assert asp.aspect == "pizza"
    assert asp.sentiment == "positive"
    assert asp.confidence == 0.9
    assert asp.text_span == (4, 9)

#Ensures extract_aspects() returns list with expected nouns
def test_extract_aspects_spacy_or_fallback():
    text = "The pizza was great but the service was bad."
    aspects =   extract_aspects(text)
    assert isinstance(aspects, list)
    assert "pizza" in aspects or "service" in aspects

# =============== Transformer Model ===============
@pytest.fixture(scope="session")
def analyzer():
    """Load model once per test session."""
    return ML_ABSA()

#Core functional test for ML_ABSA.analyze() structure
def test_analyze_returns_aspectsentiment_objects(analyzer):
    text = "The pizza was delicious but the service was terrible."
    results = analyzer.analyze(text)

    assert isinstance(results, list)
    assert all(isinstance(r, AspectSentiment) for r in results)
    assert all(0.0 <= r.confidence <= 1.0 for r in results)
    assert all(r.sentiment in ["positive", "negative", "neutral"] for r in results)

#Ensures output values are valid and typed correctly
def test_confidence_and_sentiment_values(analyzer):
    text = "The pizza was amazing and the staff were friendly."
    results = analyzer.analyze(text)
    for r in results:
        assert isinstance(r.confidence, float)
        assert r.sentiment in ["positive", "negative", "neutral"]
