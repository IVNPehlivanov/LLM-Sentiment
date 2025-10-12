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
1. Lexicon-based (rule-based, spaCy + lexicon)  
2. Transformer-based (pre-trained ABSA model)  
3. Local LLM-based (via Ollama)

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

## 3. Usage Example (Implementation 2 – Transformer-Based ABSA)

This implementation uses a **pre-trained model** from Hugging Face:  
`yangheng/deberta-v3-base-absa-v1.1`

It processes the text, extracts potential aspects (with spaCy or fallback keywords), and uses the transformer to predict sentiment for each detected aspect.

**File:** `src/transformer_absa.py`

### Example
```python
from src.transformer_absa import ML_ABSA

analyzer = ML_ABSA()

text = "The pizza was delicious but the service was terrible."
results = analyzer.analyze(text)

for r in results:
    print(f"{r.aspect} -> {r.sentiment} ({r.confidence:.2f})")
```

**Example output:**
```
pizza -> positive (0.97)
service -> negative (0.98)
```

**Helper functions (in `src/utils.py`):**
```python
extract_aspects(text)        # finds aspect terms (using spaCy + fallback)
find_aspect_span(text, aspect)  # returns (start, end) position in text
```

These make the system easier to adapt to other domains like product or hotel reviews.

---

## 4. API Documentation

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

This structure makes it easy to switch between implementations during testing and comparison.

---

## 5. Design Decisions (Implementation 2)

| Decision | Reason |
|-----------|--------|
| Transformer model (`yangheng/deberta-v3-base-absa-v1.1`) | Already fine-tuned for ABSA tasks |
| Unified API | Keeps all models interchangeable |
| spaCy + keyword fallback | Improves aspect detection across different types of reviews |
| Slow tokenizer (`use_fast=False`) | Fixes Windows compatibility issues |
| Modular `utils.py` | Allows helper functions to be shared by all implementations |
| Unit tests | Ensure consistent output and data integrity |

---

## 6. Testing

All tests for this implementation are in `tests/test_absa.py`.

To run them:
```bash
pytest -v
```

Tests include:
- Dataclass field checks  
- Aspect extraction  
- Transformer model output structure  
- Integration tests with `test_samples.json` and `evaluation_data.json`

**Example result:**
```
collected 5 items
tests/test_absa.py::test_aspect_sentiment_fields PASSED
tests/test_absa.py::test_extract_aspects_spacy_or_fallback PASSED
tests/test_absa.py::test_analyze_returns_aspectsentiment_objects PASSED
tests/test_absa.py::test_confidence_and_sentiment_values PASSED
tests/test_absa.py::test_batch_analysis_on_evaluation_data PASSED
```

✅ 5/5 tests passed successfully.

---

## 7. Exploration and Evaluation

Data for testing and evaluation is stored in:
- `data/test_samples.json` → basic functional tests  
- `data/evaluation_data.json` → realistic reviews (Amazon-style)

Notebook used:
- `notebooks/exploration.ipynb`

It runs the transformer model on real reviews and outputs:
- Extracted aspect–sentiment pairs  
- Confidence histogram  
- Sentiment distribution bar chart  
- Average inference time per text  

This helps visualize model behavior and performance.

---

## 8. Code Implementation / AI Tools Usage

Some parts of the implementation were written with the help of **ChatGPT (OpenAI GPT-5)** for:
- Structuring the project folder and base classes  
- Writing the first version of `ML_ABSA` (Transformer implementation)  
- Creating helper functions in `src/utils.py`  
- Generating and organizing unit tests with `pytest`  
- Building the exploration notebook structure  

All code was reviewed and tested manually after generation to ensure correctness and understanding.  
This collaboration is acknowledged here to avoid plagiarism concerns.

---

## 9. Next Steps
- Add Implementation 1 (Lexicon-based ABSA using spaCy + VADER)  
- Add Implementation 3 (LLM-based ABSA using Ollama)  
- Compare all three approaches in `notebooks/comparison.ipynb`  
- Add quantitative metrics (accuracy, speed) to the final report  

---