from doctr.models import ocr_predictor
from typing import Any
from .base import BaseOCR

class DoctrOCR(BaseOCR):
    def __init__(self):
        self.model = ocr_predictor(pretrained=True)

    def read_text(self, image: Any) -> list:
        # doctr model takes a list of images and returns a Document
        # image should be a numpy array representing the image
        result = self.model([image])

        # Determine image dimensions for relative to absolute coord conversion
        # image shape is (height, width, channels)
        height, width = image.shape[:2]

        results = []
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        text = word.value
                        prob = float(word.confidence)
                        # Doctr returns normalized coordinates: ((xmin, ymin), (xmax, ymax))
                        # We need to convert it to [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                        # x1,y1 = top-left
                        # x2,y2 = top-right
                        # x3,y3 = bottom-right
                        # x4,y4 = bottom-left
                        (xmin, ymin), (xmax, ymax) = word.geometry

                        x1, y1 = int(xmin * width), int(ymin * height)
                        x2, y2 = int(xmax * width), int(ymin * height)
                        x3, y3 = int(xmax * width), int(ymax * height)
                        x4, y4 = int(xmin * width), int(ymax * height)

                        bbox = [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                        results.append((bbox, text, prob))

        return results
