import easyocr
from typing import Any
from .base import BaseOCR

class EasyOCR(BaseOCR):
    def __init__(self, langs: list[str] = ['th', 'en']):
        self.reader = easyocr.Reader(langs)

    def read_text(self, image: Any) -> list:
        return self.reader.readtext(image)
