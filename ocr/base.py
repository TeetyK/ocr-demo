from abc import ABC, abstractmethod
from typing import Any

class BaseOCR(ABC):
    @abstractmethod
    def read_text(self, image: Any) -> list:
        """
        Reads text from an image.

        Args:
            image: The image to read text from.

        Returns:
            A list of tuples, where each tuple contains:
            (bounding_box, text, probability)
        """
        pass
