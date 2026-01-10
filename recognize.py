import cv2
import easyocr
from ultralytics import YOLO

from ocr_handler import ocr_plate
from utils import draw_overlay, get_cropped_plate

MODEL_PATH = "models/license_plate.pt"
INPUT_VIDEO = "sample.mp4"
OUTPUT_VIDEO = "output.mp4"
CONF_THRESH = 0.3

CROP_W, CROP_H = 360, 260
PADDING = 6
GAP = 6
BG_COLOR = (255, 255, 255)
BORDER_COLOR = (0, 255, 0)

model = YOLO(MODEL_PATH)

reader = easyocr.Reader(['en', 'fr'], gpu=True)

capture = cv2.VideoCapture(INPUT_VIDEO)

if not capture.isOpened():
    raise RuntimeError("Could not open video")

fps = capture.get(cv2.CAP_PROP_FPS)
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# Get frame count
frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
current_frame = 0
while True:
    ret, frame = capture.read()
    # Temporary to fix the issue
    if not ret or current_frame == 200:
        break

    results = model(frame, verbose=False)[0]

    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            confidence = float(box.conf[0])
            if confidence < CONF_THRESH:
                continue

            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Get cropped plate
            plate = get_cropped_plate(frame, (x1, x2, y1, y2))

            plate_text, ocr_confidence = ocr_plate(reader, plate)
            label = plate_text if plate_text else "N/A"

            # Show an overlay of the detected plate number
            frame = draw_overlay(
                frame=frame,
                full_width=width,
                full_height=height,
                cropped_width=CROP_W,
                cropped_height=CROP_H,
                padding=PADDING,
                gap=GAP,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                bg_color=BG_COLOR,
                border_color=BORDER_COLOR,
                label=label
            )
    current_frame += 1
    writer.write(frame)

capture.release()
writer.release()