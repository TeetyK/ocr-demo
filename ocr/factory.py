from .base import BaseOCR
from .easy_ocr import EasyOCR
from .tesseract_ocr import TesseractOCR

class OCRFactory:
    @staticmethod
    def get_ocr(model_name: str) -> BaseOCR:
        model_name = model_name.lower()
        if model_name == "easyocr":
            return EasyOCR()
        elif model_name == "tesseract":
            return TesseractOCR()
        else:
            raise ValueError(f"Unknown OCR model: {model_name}. Available models: 'easyocr', 'tesseract'")
