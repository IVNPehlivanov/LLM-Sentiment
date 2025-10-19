# 🧠 Aspect-Based Sentiment Analysis (ABSA)
**Course:** Data & AI 6 – Applied Computer Science  
**Deadline:** 28 Oct 2025  
**Team:** 2 students  

---

## 1. Project Overview
This project focuses on **Aspect-Based Sentiment Analysis (ABSA)**, which identifies aspects (like battery, service, or screen) in a review and determines the sentiment toward each one.  
Unlike normal sentiment analysis, ABSA works at a more detailed level — for example:

> “The pizza was delicious but the service was terrible.”  
> → pizza → positive  
> → service → negative  

The goal of the project is to build three different ABSA implementations:
1. **Lexicon-based (rule-based, spaCy + VADER)**  
2. **Transformer-based (pre-trained ABSA model)**  
3. **Local LLM-based (via Ollama)**  

All three follow the same interface so they can be easily compared.

---

## 2. Setup and Dependencies

### Setup
Clone the project and create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
```

Then install dependencies:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If you get tokenizer errors, install:
```bash
pip install sentencepiece protobuf tiktoken
```

---

## 3. Usage Examples

### Implementation 1 – Lexicon-Based ABSA (spaCy + VADER)

**File:** `src/lexicon_absa.py`  

This rule-based pipeline first extracts aspects using spaCy dependency patterns, then links nearby opinion words scored by **VADER**.  
It handles **negations**, **intensifiers**, and domain-specific verbs like *“dropping”* or *“crashing.”*

#### Example
```python
from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()

texts = [
  "The pizza was delicious but the service was terrible.",
  "The wifi kept dropping all night."
]

for t in texts:
  for r in analyzer.analyze(t):
    print(f"{r.aspect} -> {r.sentiment} ({r.confidence:.2f})")
```

#### Example Output
```
pizza -> positive (0.63)
service -> negative (0.70)
wifi -> negative (0.68)
```

**Key Features**
- spaCy noun-chunk & dependency parsing for aspect extraction  
- VADER lexicon for sentiment scoring (+ custom patch for “dropping,” “buggy,” etc.)  
- Negation and intensifier handling  
- Fallback lexicon scan for verbs missed by dependency rules  

---

### Implementation 2 – Transformer-Based ABSA

**File:** `src/transformer_absa.py`  

This implementation uses a **pre-trained model** from Hugging Face:  
`yangheng/deberta-v3-base-absa-v1.1`  

It processes text, extracts potential aspects, and predicts sentiment for each detected aspect.

#### Example
```python
from src.transformer_absa import ML_ABSA

analyzer = ML_ABSA()

text = "The pizza was delicious but the service was terrible."
results = analyzer.analyze(text)

for r in results:
    print(f"{r.aspect} -> {r.sentiment} ({r.confidence:.2f})")
```

#### Example Output
```
pizza -> positive (0.97)
service -> negative (0.98)
```

**Helper Functions (in `src/utils.py`):**
```python
extract_aspects(text)          # Finds aspect terms using spaCy + fallback keywords
find_aspect_span(text, aspect) # Returns (start, end) position in text
```

---

## 4. Unified API Documentation

All implementations use the same interface defined in `src/base.py`.

### Base Interface
```python
class ABSAAnalyzer:
    def analyze(self, text: str) -> List[AspectSentiment]:
        '''Extract aspect-sentiment pairs.'''
```

### Data Class
```python
@dataclass
class AspectSentiment:
    aspect: str
    sentiment: str       # "positive" | "negative" | "neutral"
    confidence: float
    text_span: tuple     # (start, end)
```

This unified structure allows all implementations to be used interchangeably during testing and comparison.

---

## 5. Design Decisions

### Implementation 1 (Lexicon-Based)
| Design Choice | Reason |
|----------------|--------|
| spaCy noun-chunks + dependency rules | High precision aspect extraction in short reviews |
| VADER lexicon + custom patch | Robust sentiment scoring for common failure cases (“dropping”, “buggy”, etc.) |
| Negation & intensifier handling | Captures realistic phrasing (“not helpful”, “very good”) |
| xcomp rule and proximity fallback | Handles cases like “wifi kept dropping” and “app started crashing” |
| Confidence = |mean sentiment| | Simple and interpretable scoring |

### Implementation 2 (Transformer-Based)
| Design Choice | Reason |
|----------------|--------|
| DeBERTa v3 ABSA model | Already fine-tuned for ABSA tasks |
| Unified API | Allows drop-in replacement for comparisons |
| spaCy + keyword fallback | Improves aspect coverage |
| Slow tokenizer (`use_fast=False`) | Fixes Windows compatibility issues |
| Modular `utils.py` | Shared helper functions across implementations |
| Unit tests | Ensure consistent output and data integrity |

---

## 6. Testing

All tests are located in the `tests/` folder and can be executed using:
```bash
pytest -v
```

### Implementation 1 Tests (`tests/test_lexicon_absa.py`)
- Dataclass field validation  
- Aspect detection in mixed sentiment sentences  
- Negation and intensifier handling  
- Custom lexicon words (e.g., “dropping”)  
- Batch testing with `data/test_samples.json`  

### Implementation 2 Tests (`tests/test_absa.py`)
- Dataclass structure checks  
- Aspect extraction verification  
- Transformer model inference tests  
- Confidence and sentiment range assertions  
- Integration with evaluation dataset  

#### Example Test Run
```
collected 10 items
tests/test_absa.py::test_aspect_sentiment_fields PASSED
tests/test_absa.py::test_extract_aspects_spacy_or_fallback PASSED
tests/test_absa.py::test_analyze_returns_aspectsentiment_objects PASSED
tests/test_absa.py::test_confidence_and_sentiment_values PASSED
tests/test_absa.py::test_batch_analysis_on_evaluation_data PASSED
tests/test_lexicon_absa.py::test_analyze_returns_valid_objects PASSED
tests/test_lexicon_absa.py::test_detects_multiple_aspects PASSED
tests/test_lexicon_absa.py::test_handles_intensifiers_and_negation PASSED
tests/test_lexicon_absa.py::test_dropping_word_in_custom_lexicon_is_negative PASSED
tests/test_lexicon_absa.py::test_batch_analysis_on_test_data PASSED
```
✅ 10/10 tests passed successfully.

---

## 7. Exploration and Evaluation

Data for testing and evaluation is stored in:
- `data/test_samples.json` → basic functional tests  
- `data/evaluation_data.json` → realistic multi-aspect reviews  

Notebook used:
- `notebooks/exploration.ipynb`

The notebook visualizes:
- Extracted aspect–sentiment pairs  
- Confidence distribution  
- Sentiment class frequencies  
- Inference speed comparisons  

---

## 8. AI Tools and Collaboration

Some components were developed with the help of **ChatGPT (OpenAI GPT-5)** for:
- Structuring project folders and base classes  
- Drafting the first versions of `LexiconABSA` and `ML_ABSA`  
- Writing helper utilities and unit tests  
- Creating README and documentation templates  

All code was manually verified, refined, and tested by the team to ensure full understanding and correctness.  
This contribution is acknowledged here to maintain academic transparency.

---

## 9. Next Steps

- Add **Implementation 3 (LLM-based ABSA)** using Ollama  
- Extend notebooks for direct comparison of all three approaches  
- Add quantitative metrics (accuracy, latency)  
- Include qualitative error analysis in the final report  

---

## ✅ Status Summary

| Implementation | Status | Tests | Description |
|----------------|:-------:|:------:|-------------|
| Lexicon-Based (spaCy + VADER) | ✅ Completed | ✅ Passed | Rule-based with negation, intensifiers, and custom lexicon |
| Transformer-Based (DeBERTa ABSA) | ✅ Completed | ✅ Passed | Pre-trained model from Hugging Face |
| LLM-Based (Ollama) | ⏳ In Progress | ⏳ Pending | JSON prompt-based ABSA extraction |

---
