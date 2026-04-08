from .base import BaseOCR
from .easy_ocr import EasyOCR
from .tesseract_ocr import TesseractOCR
from .paddle_ocr import PaddleOCRWrapper
from .doctr_ocr import DoctrOCR

class OCRFactory:
    @staticmethod
    def get_ocr(model_name: str) -> BaseOCR:
        model_name = model_name.lower()
        if model_name == "easyocr":
            return EasyOCR()
        elif model_name == "tesseract":
            return TesseractOCR()
        elif model_name == "paddleocr":
            return PaddleOCRWrapper()
        elif model_name == "doctr":
            return DoctrOCR()
        else:
            raise ValueError(f"Unknown OCR model: {model_name}. Available models: 'easyocr', 'tesseract', 'paddleocr', 'doctr'")
