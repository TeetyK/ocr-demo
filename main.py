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
        choices=["easyocr", "tesseract", "paddleocr", "doctr"],
        help="OCR model to use (default: easyocr)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="./datasets/1.jpg",
        help="Path to the image file (default: ./datasets/1.jpg)"
    )
    parser.add_argument(
        "--expected",
        type=str,
        default=None,
        help="Expected text to calculate CER (Character Error Rate)"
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

    predicted_texts = []
    for (bbox, text, prob) in result:
        print(f"{text} | {prob:.2f}")
        predicted_texts.append(text)

    if args.expected is not None:
        import jiwer
        predicted_text = " ".join(predicted_texts)
        # Using Character Error Rate (CER) as the metric
        cer = jiwer.cer(args.expected, predicted_text)
        print(f"\n--- Metrics ---")
        print(f"Expected Text : {args.expected}")
        print(f"Predicted Text: {predicted_text}")
        print(f"CER (Character Error Rate): {cer:.4f}")

if __name__ == "__main__":
    main()
