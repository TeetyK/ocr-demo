import cv2
import argparse
import sys
from ocr import OCRFactory

def main():
    parser = argparse.ArgumentParser(description="Run OCR on an image.")
    parser.add_argument(
        "--model",
        type=str,
        default="easyocr",
        choices=["easyocr", "tesseract"],
        help="OCR model to use (default: easyocr)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="./datasets/1.jpg",
        help="Path to the image file (default: ./datasets/1.jpg)"
    )

    args = parser.parse_args()

    print(f"Using model: {args.model}")
    print(f"Reading image: {args.image}")

    try:
        reader = OCRFactory.get_ocr(args.model)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not read image at {args.image}")
        sys.exit(1)

    result = reader.read_text(image)
    for (bbox, text, prob) in result:
        print(f"{text} | {prob:.2f}")

if __name__ == "__main__":
    main()
