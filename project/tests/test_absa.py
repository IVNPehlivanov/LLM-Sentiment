# ---------------- IMPLEMENTATION 2 TESTS ---------------- #
import pytest
import json
from pathlib import Path
import sys, os

from project.src.lim_absa import LLM_ABSA

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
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



# ---------------- IMPLEMENTATION 1 TESTS ---------------- #

from src.lexicon_absa import LexiconABSA


# ---- Basic DataClass Tests ---- #
def test_aspect_sentiment_fields():
    asp = AspectSentiment(aspect="pizza", sentiment="positive", confidence=0.9, text_span=(4, 9))
    assert asp.aspect == "pizza"
    assert asp.sentiment == "positive"
    assert asp.confidence == 0.9
    assert asp.text_span == (4, 9)


# ---- Fixture: Lexicon Analyzer ---- #
@pytest.fixture(scope="session")
def analyzer():
    """Provide a shared LexiconABSA instance for all tests."""
    return LexiconABSA()


# ---- Core API Contract Tests ---- #
def test_analyze_returns_valid_objects(analyzer):
    """Analyzer must return a list of AspectSentiment objects with valid fields."""
    text = "The pizza was delicious but the service was terrible."
    results = analyzer.analyze(text)

    assert isinstance(results, list)
    assert all(isinstance(r, AspectSentiment) for r in results)

    for r in results:
        assert r.sentiment in ["positive", "negative", "neutral"]
        assert 0.0 <= r.confidence <= 1.0
        assert isinstance(r.aspect, str)
        assert r.text_span is None or (isinstance(r.text_span, tuple) and len(r.text_span) == 2)


def test_detects_multiple_aspects(analyzer):
    """Should find both positive and negative aspects in mixed-sentiment sentences."""
    text = "The pizza was delicious but the service was terrible."
    results = analyzer.analyze(text)
    aspects = {r.aspect: r.sentiment for r in results}

    assert "pizza" in aspects
    assert "service" in aspects
    assert aspects["pizza"] == "positive"
    assert aspects["service"] == "negative"


def test_handles_intensifiers_and_negation(analyzer):
    """Ensure intensifiers and negations affect polarity as expected."""
    text_pos = "The battery life is very good."
    text_neg = "The staff were not helpful."
    pos_result = analyzer.analyze(text_pos)
    neg_result = analyzer.analyze(text_neg)

    pos_aspect = {r.aspect: r.sentiment for r in pos_result}
    neg_aspect = {r.aspect: r.sentiment for r in neg_result}

    assert pos_aspect.get("life") == "positive"
    assert neg_aspect.get("staff") == "negative"


def test_dropping_word_in_custom_lexicon_is_negative(analyzer):
    """Custom lexicon patch should make 'dropping' clearly negative."""
    text = "The wifi kept dropping all night."
    result = analyzer.analyze(text)
    aspects = {r.aspect: r.sentiment for r in result}
    assert "wifi" in aspects
    assert aspects["wifi"] == "negative"


# ---- Optional Integration Test ---- #
@pytest.mark.integration
def test_batch_analysis_on_test_data(analyzer):
    """Run analyzer on multiple test samples from data/test_samples.json."""
    data_path = Path(__file__).parent.parent / "data" / "test_samples.json"
    if not data_path.exists():
        pytest.skip("test_samples.json not found")

    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    for text in samples:
        results = analyzer.analyze(text)
        assert all(isinstance(r, AspectSentiment) for r in results)
        assert all(r.sentiment in ["positive", "negative", "neutral"] for r in results)


# ---------------- IMPLEMENTATION 3 TESTS (LLMABSA) ---------------- #
from project.src.lim_absa import LLM_ABSA

def test_llm_absa_interface():
    """
    Ensure LLMABSA returns a valid list of AspectSentiment objects.
    (Requires a local Ollama model to be installed and running.)
    """
    analyzer = LLM_ABSA(model="tinydolphin")
    text = "The pizza was amazing but the service was slow."
    results = analyzer.analyze(text)

    assert isinstance(results, list)
    assert all(isinstance(r, AspectSentiment) for r in results)
    for r in results:
        assert r.sentiment in ["positive", "negative", "neutral"]
        assert 0.0 <= r.confidence <= 1.0
