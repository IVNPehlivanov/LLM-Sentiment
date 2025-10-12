# ---------------- IMPLEMENTATION 2 TESTS ---------------- #
import pytest
import json
from pathlib import Path

from src.transformer_absa import ML_ABSA
from src.base import AspectSentiment
from src.utils import extract_aspects


def test_aspect_sentiment_fields():
    asp = AspectSentiment(aspect="pizza", sentiment="positive", confidence=0.9, text_span=(4, 9))
    assert asp.aspect == "pizza"
    assert asp.sentiment == "positive"
    assert asp.confidence == 0.9
    assert asp.text_span == (4, 9)


def test_extract_aspects_spacy_or_fallback():
    text = "The pizza was great but the service was bad."
    aspects = extract_aspects(text)
    assert isinstance(aspects, list)
    assert any(a in aspects for a in ["pizza", "service"])


@pytest.fixture(scope="session")
def analyzer():
    return ML_ABSA()


def test_analyze_returns_aspectsentiment_objects(analyzer):
    data_path = Path(__file__).parent.parent / "data" / "test_samples.json"
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    for text in samples:
        results = analyzer.analyze(text)
        assert isinstance(results, list)
        assert all(isinstance(r, AspectSentiment) for r in results)
        assert all(r.sentiment in ["positive", "negative", "neutral"] for r in results)
        assert all(0.0 <= r.confidence <= 1.0 for r in results)


def test_confidence_and_sentiment_values(analyzer):
    data_path = Path(__file__).parent.parent / "data" / "test_samples.json"
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    results = analyzer.analyze(samples[0])
    for r in results:
        assert isinstance(r.confidence, float)
        assert r.sentiment in ["positive", "negative", "neutral"]


@pytest.mark.slow
def test_batch_analysis_on_evaluation_data(analyzer):
    data_path = Path(__file__).parent.parent / "data" / "evaluation_data.json"
    if not data_path.exists():
        pytest.skip("evaluation_data.json not found")

    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    for text in samples[:5]:
        results = analyzer.analyze(text)
        assert isinstance(results, list)
        assert all(isinstance(r, AspectSentiment) for r in results)
        assert all(0.0 <= r.confidence <= 1.0 for r in results)
