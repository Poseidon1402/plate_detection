import cv2
import re
import easyocr
import numpy as np

def preprocess_for_ocr(roi_bgr: np.ndarray) -> np.ndarray:
    # Increase the image size
    roi = cv2.resize(roi_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    gray = cv2.equalizeHist(gray)

    # Binarisation (Otsu)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def normalize_plate_text(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def ocr_plate(reader: easyocr.Reader, roi_bgr: np.ndarray) -> tuple[str, float]:
    if roi_bgr is None or roi_bgr.size == 0:
        return "", 0.0

    th = preprocess_for_ocr(roi_bgr)

    # EasyOCR return: [ [bbox, text, conf], ... ]
    results = reader.readtext(th, detail=1, paragraph=False)

    if not results:
        return "", 0.0

    # Take the best result
    best_bbox, best_text, best_conf = max(results, key=lambda r: float(r[2]))
    best_text = normalize_plate_text(best_text)
    return best_text, float(best_conf)