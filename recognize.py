import cv2
from ultralytics import YOLO

MODEL_PATH = "models/license_plate.pt"
INPUT_VIDEO = "sample.mp4"
OUTPUT_VIDEO = "output.mp4"
CONF_THRESH = 0.3

CROP_W, CROP_H = 160, 60
PADDING = 6
GAP = 6
BG_COLOR = (255, 255, 255)
BORDER_COLOR = (0, 255, 0)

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

            # Cropped plate
            plate_crop = frame[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            # Resize the cropped plate
            thumb = cv2.resize(plate_crop, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)

            overlay_w = CROP_W + 2 * PADDING
            overlay_h = CROP_H + 2 * PADDING

            ox1 = x1
            ox2 = ox1 + overlay_w
            ox2 = min(width, ox2)
            ox1 = max(0, ox2 - overlay_w)

            oy2 = y1 - GAP
            oy1 = oy2 - overlay_h

            # If there is not enough place on the top
            if oy1 < 0:
                oy1 = y2 + GAP
                oy2 = oy1 + overlay_h
                if oy2 > height:
                    continue  # No place

            frame[oy1:oy2, ox1:ox2] = BG_COLOR
            # Border
            cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), BORDER_COLOR, 2)

            tx1 = ox1 + PADDING
            ty1 = oy1 + PADDING
            tx2 = min(ox2 - PADDING, tx1 + CROP_W)
            ty2 = min(oy2 - PADDING, ty1 + CROP_H)

            paste_w = max(0, tx2 - tx1)
            paste_h = max(0, ty2 - ty1)

            if paste_w > 0 and paste_h > 0:
                thumb2 = cv2.resize(thumb, (paste_w, paste_h), interpolation=cv2.INTER_AREA)
                frame[ty1:ty2, tx1:tx2] = thumb2
    writer.write(frame)

capture.release()
writer.release()