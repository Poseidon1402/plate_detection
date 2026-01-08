import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque

MODEL_PATH = "models/license_plate.pt"
INPUT_VIDEO = "sample.mp4"
OUTPUT_VIDEO = "output.mp4"
CONF_THRESH = 0.3

model = YOLO(MODEL_PATH)

capture = cv2.VideoCapture(INPUT_VIDEO)

if not capture.isOpened():
    raise RuntimeError("Could not open video")

fps = capture.get(cv2.CAP_PROP_FPS)
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

while True:
    ret, frame = capture.read()
    if not ret:
        break

    results = model(frame, verbose=False)[0]

    if results.boxes is not None and len(results.boxes) > 0:
        for box in results.boxes:
            confidence = float(box.conf[0])
            if confidence < CONF_THRESH:
                continue

            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Draw the bounding boxes
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{confidence:.2f}",
                (x1, max(0, y1 - 1)),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=(0, 255, 0),
                thickness=2,
                lineType=cv2.LINE_AA
            )

    writer.write(frame)

capture.release()
writer.release()