
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class AspectSentiment:
    """
    Data class for aspect–sentiment pairs.
    """
    aspect: str                      # The aspect/feature mentioned
    sentiment: str                   # 'positive', 'negative', or 'neutral'
    confidence: float                # Confidence score (0.0 to 1.0)
    text_span: Tuple[int, int] = None  # Optional: (start, end) in the original text


class ABSAAnalyzer(ABC):
    """
    Base class/interface for all ABSA implementations.
    """

    @abstractmethod
    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Analyze text and extract aspect–sentiment pairs.

        Args:
            text: Input text to analyze

        Returns:
            List of AspectSentiment objects
        """
        raise NotImplementedError
