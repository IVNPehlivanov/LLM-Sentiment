# 🧠 Aspect-Based Sentiment Analysis (ABSA)
**Course:** Data & AI 6 – Applied Computer Science  
**Deadline:** 28 Oct 2025  
**Team:** Kaloyan Ivanov, Ivan Pehlivanov

---

## 1. Project Overview
This project focuses on **Aspect-Based Sentiment Analysis (ABSA)**, which identifies aspects (like *battery*, *service*, or *screen*) in a review and determines the sentiment toward each one.  
Unlike standard sentiment analysis, ABSA operates at a finer granularity — for example:

> “The pizza was delicious but the service was terrible.”  
> → pizza → positive  
> → service → negative  

Three independent ABSA implementations were built and compared:
1. **Lexicon-based (rule-based, spaCy + VADER)**  
2. **Transformer-based (pre-trained DeBERTa model)**  
3. **Local LLM-based (Ollama model)**  

All three share a **unified interface**, enabling consistent benchmarking and evaluation.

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

If you get tokenizer errors:
```bash
pip install sentencepiece protobuf tiktoken
```

For **Ollama LLM integration**, install and pull a local model (tinydolphin is used because it is lightweight):
```bash
ollama pull tinydolphin
```

---

## 3. Implementations Overview

### 🧩 Implementation 1 – Lexicon-Based ABSA (spaCy + VADER)
**File:** `src/lexicon_absa.py`  
- Extracts aspects using **spaCy dependency parsing**  
- Scores sentiment using **VADER**, with custom lexicon patches for domain terms  
- Handles negations and intensifiers  
- Returns structured `AspectSentiment` objects  

**Example**
```python
from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()
analyzer.analyze("The pizza was delicious but the service was terrible.")
```

---

### 🤖 Implementation 2 – Transformer-Based ABSA (DeBERTa)
**File:** `src/transformer_absa.py`  
- Uses the Hugging Face model `yangheng/deberta-v3-base-absa-v1.1`  
- Predicts aspect-level sentiments via fine-tuned transformer layers  
- Includes preprocessing and fallback extraction utilities in `utils.py`

**Example**
```python
from src.transformer_absa import ML_ABSA

analyzer = ML_ABSA()
analyzer.analyze("The battery life is short but the screen is great.")
```

---

### 🧠 Implementation 3 – LLM-Based ABSA (Ollama)
**File:** `src/llm_absa.py`  
- Uses **Ollama local LLMs** (tinydolphin) for prompt-based ABSA  
- Provides **JSON-formatted extraction** of aspect–sentiment pairs  
- Uses temperature control and concise prompts for reproducible results  
- Ideal for **context-rich** or **long-form** customer reviews  

**Example**
```python
from src.llm_absa import LLM_ABSA

analyzer = LLM_ABSA(model="tinydolphin")
analyzer.analyze("The app is beautiful but keeps crashing when uploading files.")
```

---

## 4. Unified Interface

All implementations use the same API:

```python
class ABSAAnalyzer:
    def analyze(self, text: str) -> List[AspectSentiment]:
        '''Extract aspect-sentiment pairs.'''
```

And return:

```python
@dataclass
class AspectSentiment:
    aspect: str
    sentiment: str       # "positive" | "negative" | "neutral"
    confidence: float
    text_span: tuple     # (start, end)
```

---

## 5. Evaluation and Comparison

### Notebook: `notebooks/exploration.ipynb`

The notebook runs **quantitative and qualitative comparisons** across all three models on the same dataset.

**Metrics Evaluated:**
- Accuracy (vs ground-truth labels)
- Average inference time per sample
- Sentiment class distribution
- Confidence calibration

| Model | Accuracy | Avg Time / Sample (s) | Strengths | Weaknesses |
|--------|-----------|----------------------|------------|-------------|
| LexiconABSA | 0.55 | 0.00 | Fast, interpretable, no training data | Limited context, weak sarcasm handling |
| ML_ABSA | 0.78 | 0.25 | Balanced accuracy, scalable | Requires labeled data, domain-sensitive |
| LLM_ABSA (Ollama) | 0.83 | 0.72 | Strong contextual understanding, flexible | Slower inference, higher resource use |

---

## 6. Visual Insights

The exploration notebook visualizes:
- **Aspect–Sentiment pairs per model**
- **Accuracy vs. Speed trade-off**
- **Sentiment frequency histograms**
- **Qualitative error examples**

Example visualization:

```python
plt.title("Model Accuracy vs Speed")
sns.barplot(x='model', y='accuracy', data=df_perf, color='skyblue')
sns.lineplot(x='model', y='avg_time_per_sample_s', data=df_perf, color='orange', marker='o')
```

---

## 7. Results Summary

- **LexiconABSA** → Best for quick, explainable results  
- **ML_ABSA** → Best trade-off between accuracy and performance  
- **LLM_ABSA (Ollama)** → Best contextual accuracy and nuance  

All three implementations follow a consistent data structure and can be benchmarked interchangeably.

---

## 8. Testing

Tests are located in the `tests/` folder and cover:
- Dataclass validity  
- Aspect extraction correctness  
- Sentiment polarity consistency  
- Performance regression checks  

Run all tests:
```bash
pytest -v
```

---

## 9. AI Tools and Acknowledgments

Assistance via **ChatGPT (OpenAI GPT-5)** was used for:
- Structuring code and interfaces  
- Creating helper functions and evaluation utilities  
- Refining README and visualization formatting  

All code was reviewed and validated by us to ensure no mistakes were made.

---

