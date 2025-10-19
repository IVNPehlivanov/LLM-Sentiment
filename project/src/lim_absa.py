from typing import List, Tuple
import json
import subprocess
from .base import ABSAAnalyzer, AspectSentiment


class LLM_ABSA(ABSAAnalyzer):

    def __init__(self, model: str = "llama3") -> None:
        """
        Args:
            model: Name of the local Ollama model (e.g., 'llama3', 'mistral', etc.)
        """
        self.model = model

    # -------------------------------------------------------------------------
    # Prompt construction
    # -------------------------------------------------------------------------
    def _build_prompt(self, text: str) -> str:
        return f"""
You are an advanced Aspect-Based Sentiment Analysis (ABSA) system.

Your goal:
- Extract all relevant ASPECTS (products, features, entities) from the given text.
- For each aspect, assign a SENTIMENT ('positive', 'negative', or 'neutral').
- Estimate a CONFIDENCE value between 0.0 and 1.0 based on your certainty.

Return ONLY valid JSON in this exact format:
[
  {{"aspect": "battery", "sentiment": "positive", "confidence": 0.92}},
  {{"aspect": "camera", "sentiment": "negative", "confidence": 0.74}}
]

Text:
{text}
"""

    # -------------------------------------------------------------------------
    # Ollama API call
    # -------------------------------------------------------------------------
    def _query_ollama(self, prompt: str) -> str:
        """
        Runs a local Ollama model and returns the raw text output.
        """
        try:
            result = subprocess.run(
                ["ollama", "run", self.model],
                input=prompt.encode("utf-8"),
                capture_output=True,
                timeout=60,
            )
            return result.stdout.decode("utf-8", errors="ignore")
        except Exception as e:
            print("⚠️ Ollama call failed:", e)
            return "[]"

    # -------------------------------------------------------------------------
    # Parsing & analysis
    # -------------------------------------------------------------------------
    def _parse_output(self, output: str):
        """
        Extract JSON array from the LLM output safely.
        """
        try:
            start = output.find("[")
            end = output.rfind("]") + 1
            if start == -1 or end == -1:
                return []
            return json.loads(output[start:end])
        except Exception:
            return []

    # -------------------------------------------------------------------------
    # Main interface method
    # -------------------------------------------------------------------------
    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Perform aspect-based sentiment analysis using an LLM.
        """
        prompt = self._build_prompt(text)
        output = self._query_ollama(prompt)
        parsed = self._parse_output(output)

        results: List[AspectSentiment] = []
        for item in parsed:
            try:
                results.append(
                    AspectSentiment(
                        aspect=item.get("aspect", "").lower(),
                        sentiment=item.get("sentiment", "neutral").lower(),
                        confidence=float(item.get("confidence", 0.0)),
                        text_span=None,
                    )
                )
            except Exception:
                continue

        return results
