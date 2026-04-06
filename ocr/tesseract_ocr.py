import pytesseract
from pytesseract import Output
from typing import Any
from .base import BaseOCR

class TesseractOCR(BaseOCR):
    def __init__(self, lang: str = 'tha+eng'):
        self.lang = lang

    def read_text(self, image: Any) -> list:
        # returns dict with 'text', 'left', 'top', 'width', 'height', 'conf'
        data = pytesseract.image_to_data(image, lang=self.lang, output_type=Output.DICT)

        results = []
        n_boxes = len(data['text'])
        for i in range(n_boxes):
            if int(data['conf'][i]) > -1 and data['text'][i].strip() != '':
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                bbox = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
                text = data['text'][i]
                prob = float(data['conf'][i]) / 100.0  # normalize to 0-1
                results.append((bbox, text, prob))

        return results
