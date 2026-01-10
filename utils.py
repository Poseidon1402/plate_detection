import cv2

def get_cropped_plate(frame: cv2.Mat, coordinates: tuple[int, int, int, int]):
    """Getting the cropped plate"""
    x1, x2, y1, y2 = coordinates
    cropped_plate = frame[y1:y2, x1:x2]
    return cropped_plate

def draw_overlay(frame,
                 full_width,
                 full_height,
                 cropped_width,
                 cropped_height,
                 padding,
                 gap,
                 x1, y1, x2, y2,
                 bg_color,
                 border_color,
                 label):
    """Draw plate overlay on top of frame"""
    plate_crop = frame[y1:y2, x1:x2]
    if plate_crop.size == 0:
        return frame

    # Resize the cropped plate
    thumb = cv2.resize(plate_crop, (cropped_width, cropped_height), interpolation=cv2.INTER_AREA)

    overlay_w = cropped_width + 2 * padding
    overlay_h = cropped_height + 2 * padding

    ox1 = x1
    ox2 = ox1 + overlay_w
    ox2 = min(full_width, ox2)
    ox1 = max(0, ox2 - overlay_w)

    oy2 = y1 - gap
    oy1 = oy2 - overlay_h

    # If there is not enough place on the top
    if oy1 < 0:
        oy1 = y2 + gap
        oy2 = oy1 + overlay_h
        if oy2 > full_height:
            return frame

    frame[oy1:oy2, ox1:ox2] = bg_color
    # Border
    cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), border_color, 2)
    cv2.putText(frame, label, (x1, y1 - 300), cv2.FONT_HERSHEY_SIMPLEX, 3, border_color, 5)

    tx1 = ox1 + padding
    ty1 = oy1 + padding
    tx2 = min(ox2 - padding, tx1 + cropped_width)
    ty2 = min(oy2 - padding, ty1 + cropped_height)

    paste_w = max(0, tx2 - tx1)
    paste_h = max(0, ty2 - ty1)

    if paste_w > 0 and paste_h > 0:
        thumb2 = cv2.resize(thumb, (paste_w, paste_h), interpolation=cv2.INTER_AREA)
        frame[ty1:ty2, tx1:tx2] = thumb2

    return frame