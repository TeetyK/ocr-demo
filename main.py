import easyocr
import cv2
def main():
    reader = easyocr.Reader(['th','en'])
    image = cv2.imread('.\\datasets\\1.jpg')
    result = reader.readtext(image)
    for (bbox , text , prob) in result:
        print(f"{text} | {prob:.2f}")

if __name__ == "__main__":
    main()
