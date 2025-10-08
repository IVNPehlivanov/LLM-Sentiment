
from typing import List
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from .base import ABSAAnalyzer, AspectSentiment
from .utils import extract_aspects, find_aspect_span
import torch

class ML_ABSA(ABSAAnalyzer):
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1"):
        print(f"[ML_ABSA] Loading pre-trained model: {model_name}")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = 0 if torch.cuda.is_available() else -1

        self.pipeline = pipeline(
            "text-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            return_all_scores=True,
        )

    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Analyze text and extract aspect–sentiment pairs.
        """
        aspects = extract_aspects(text)
        results = []

        for aspect in aspects:
            # Try pipeline with text-pair support
            try:
                preds = self.pipeline(text, aspect)
            except TypeError:
                # fallback: single string format
                input_str = f"[ASPECT] {aspect} [TEXT] {text}"
                preds = self.pipeline(input_str)

            # Unwrap nested list format if needed
            if isinstance(preds, list) and isinstance(preds[0], list):
                preds = preds[0]

            # Sort predictions by confidence
            preds = sorted(preds, key=lambda x: x["score"], reverse=True)
            best = preds[0]

            result = AspectSentiment(
                aspect=aspect,
                sentiment=best["label"].lower(),
                confidence=float(best["score"]),
                text_span=find_aspect_span(text, aspect)
            )
            results.append(result)

        return results
