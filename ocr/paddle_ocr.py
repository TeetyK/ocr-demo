from paddleocr import PaddleOCR
from typing import Any
from .base import BaseOCR

class PaddleOCRWrapper(BaseOCR):
    def __init__(self, lang: str = 'en'):
        # use_angle_cls is deprecated, use_textline_orientation is the new name according to logs
        self.ocr = PaddleOCR(use_textline_orientation=True, lang=lang)

    def read_text(self, image: Any) -> list:
        # returns list of list of [ [x,y,x,y,x,y,x,y], (text, prob) ]
        # However, looking at paddleocr output: [[[x1, y1], [x2, y2], [x3, y3], [x4, y4]], ('text', prob)]
        # using ocr.ocr() instead of predict() as predict is throwing error on cls
        # wait, ocr.ocr() returns a list where each element represents a line.
        # Let's inspect again if needed, but normally ocr(img) gives:
        # [[[[[x, y], [x, y], [x, y], [x, y]], ('text', prob)], ...]]

        # We saw predict threw: NotImplementedError, and ocr threw TypeError for cls=True.
        # Let's just use self.ocr.ocr(image)
        raw_result = self.ocr.ocr(image)

        results = []
        if raw_result and len(raw_result) > 0 and raw_result[0] is not None:
            # raw_result is a list of lines for each image, so raw_result[0] are the lines for the image
            for line in raw_result[0]:
                bbox = line[0]
                text, prob = line[1]
                # Cast prob to float
                results.append((bbox, text, float(prob)))

        return results
