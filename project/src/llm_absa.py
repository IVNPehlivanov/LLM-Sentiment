from typing import List
import subprocess
from .base import ABSAAnalyzer, AspectSentiment
import json
import re


class LLM_ABSA(ABSAAnalyzer):

    def __init__(self, model: str = "llama3") -> None:
        self.model = model

    def _build_prompt(self, text: str) -> str:
        return f"""You are an expert at Aspect-Based Sentiment Analysis (ABSA).

Extract aspects (product features, attributes, or entities) and their sentiments from this review.

RULES:
1. Focus on meaningful product aspects (e.g., "battery life", "screen quality", "customer service")
2. Avoid generic terms like "product", "item", or adjectives without context
3. Detect sarcasm and irony (e.g., "fantastic update" followed by complaints = negative)
4. Handle contrastive statements (e.g., "X is great but Y is terrible")
5. Handle negations correctly (e.g., "not good" = negative)
6. Sentiment must be: "positive", "negative", or "neutral"
7. Confidence: 0.0 to 1.0

OUTPUT: Valid JSON array only. No markdown, no explanations, no extra text.

FORMAT:
[
  {{"aspect": "battery life", "sentiment": "negative", "confidence": 0.91}},
  {{"aspect": "screen quality", "sentiment": "positive", "confidence": 0.87}}
]

REVIEW:
{text}

JSON:"""

    def _query_ollama(self, prompt: str) -> str:
        """Runs a local Ollama model and returns the output."""
        try:
            result = subprocess.run(
                ["ollama", "run", self.model],
                input=prompt.encode("utf-8"),
                capture_output=True,
                timeout=60,
            )
            return result.stdout.decode("utf-8", errors="ignore")

        except subprocess.TimeoutExpired:
            print("⚠️ Ollama timeout")
            return "[]"
        except FileNotFoundError:
            print("⚠️ Ollama not found - is it installed?")
            return "[]"
        except Exception as e:
            print(f"⚠️ Ollama error: {e}")
            return "[]"

    def _parse_output(self, output: str) -> List[dict]:
        """Extract and parse JSON array from LLM output."""
        # Remove markdown code blocks if present
        output = re.sub(r'```json\s*', '', output)
        output = re.sub(r'```\s*', '', output)

        # Find all JSON arrays in the output
        matches = re.findall(r'\[[\s\S]*?\]', output)

        for match in matches:
            try:
                data = json.loads(match)
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                continue

        print(f"⚠️ Failed to parse JSON")
        return []

    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Perform aspect-based sentiment analysis using the LLM.
        """
        prompt = self._build_prompt(text)
        output = self._query_ollama(prompt)
        parsed = self._parse_output(output)

        results: List[AspectSentiment] = []

        for item in parsed:
            if not isinstance(item, dict):
                continue

            aspect = item.get("aspect", "")
            sentiment = item.get("sentiment", "neutral")
            confidence = item.get("confidence", 0.0)

            # Skip empty or generic aspects
            if not aspect or aspect.lower() in ["product", "item", "device", "thing"]:
                continue

            try:
                results.append(
                    AspectSentiment(
                        aspect=str(aspect).strip().lower(),
                        sentiment=str(sentiment).strip().lower(),
                        confidence=float(confidence),
                        text_span=None,
                    )
                )
            except (ValueError, TypeError):
                print(f"⚠️ Skipping malformed record: {item}")
                continue

        return results