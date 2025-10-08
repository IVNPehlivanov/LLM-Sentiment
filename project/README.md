# 🧠 Aspect-Based Sentiment Analysis (ABSA)

### Data & AI 6 – Applied Computer Science  
**Deadline:** 28 Oct 2025  
**Team:** 2 students  

---

## 3. Implementation 2 - Transformer-Based ABSA

This implementation uses a **pre-trained transformer model** from Hugging Face called  
`yangheng/deberta-v3-base-absa-v1.1`.

### 🔹 How it works
- Uses a transformer model fine-tuned for aspect-based sentiment tasks.  
- The text is processed and candidate aspects are extracted with spaCy + fallback keywords.  
- Each detected aspect is paired with the text and sent through the transformer to predict sentiment.  
- The output is standardized as a list of `AspectSentiment` objects.

### 🔹 File location
```
src/transformer_absa.py
```

### 🔹 Code example
```python
from src.transformer_absa import ML_ABSA

analyzer = ML_ABSA()
text = "The pizza was delicious but the service was terrible."

results = analyzer.analyze(text)

for r in results:
    print(f"{r.aspect} -> {r.sentiment} ({r.confidence:.2f})")
```

**Example Output:**
```
pizza -> positive (0.97)
service -> negative (0.98)
```

### 🔹 Helper functions

Defined in `src/utils.py`:

```python
extract_aspects(text)        # finds aspect terms (using spaCy + fallback)
find_aspect_span(text, aspect)  # returns (start, end) position in text
```

These helpers make the system adaptable for other domains (e.g. hotel or product reviews).

### 🔹 Exploration

We tested our implementation with the file:

```
data/test_samples.json
```

and visualized the results in:

```
notebooks/exploration.ipynb
```

After improving `extract_aspects`, the model correctly identifies aspects like `battery`, `camera`, `room`, and `wifi` in addition to the usual ones (`pizza`, `service`, etc.).

---

## 4. Unified API

All implementations inherit from the same base interface.

**Base Interface (`src/base.py`):**
```python
class ABSAAnalyzer:
    def analyze(self, text: str) -> List[AspectSentiment]:
        '''Extract aspect-sentiment pairs.'''
```

**Data Class:**
```python
@dataclass
class AspectSentiment:
    aspect: str
    sentiment: str       # "positive" | "negative" | "neutral"
    confidence: float
    text_span: tuple     # (start, end)
```

This ensures every implementation can be called the same way.

---

## 5. Testing

Unit tests are located in:
```
tests/test_absa.py
```

To run them:
```bash
pytest -v
```

**Tests cover:**
- Base data structure (`AspectSentiment`)
- Helper functions (`extract_aspects`, `find_aspect_span`)
- Transformer model outputs and structure
- Integration test with all samples in `data/test_samples.json`

**Example terminal output:**
```
collected 6 items
tests/test_absa.py::test_aspect_sentiment_fields PASSED
tests/test_absa.py::test_extract_aspects_spacy_or_fallback PASSED
tests/test_absa.py::test_find_aspect_span_positions PASSED
tests/test_absa.py::test_analyze_returns_aspectsentiment_objects PASSED
tests/test_absa.py::test_confidence_and_sentiment_values PASSED
tests/test_absa.py::test_batch_analysis_on_test_samples PASSED
```

---

## 6. Design Decisions (Implementation 2)

| Decision | Reason |
|-----------|--------|
| **Transformer model (`yangheng/deberta-v3-base-absa-v1.1`)** | Pre-trained specifically for ABSA, no retraining needed |
| **Unified API** | Keeps all implementations interchangeable |
| **spaCy + keyword fallback** | More reliable aspect detection across domains |
| **Slow tokenizer (`use_fast=False`)** | Fixes compatibility issues with Windows and tiktoken |
| **Modular `utils.py`** | Allows reuse of shared functions across all implementations |
| **Unit tests** | Ensure the code stays consistent and outputs are correct |

---

## 7. Next Steps

- Finish **Implementation 1** (Lexicon-Based spaCy + VADER)  
- Implement **Implementation 3** (LLM-Based using Ollama)  
- Compare all three in `notebooks/comparison.ipynb`  
- Add performance and accuracy results to the final report  

---
