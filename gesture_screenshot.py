"""
Gesture Screenshot (custom region)
----------------------------------
You pick a rectangle on your screen. Then, whenever you hold an OPEN PALM
(all 5 fingers up) in front of the webcam for ~1 second, the app saves a
screenshot of ONLY that rectangle.

Install:   pip install opencv-python mediapipe mss numpy
Run:       python gesture_screenshot.py

Controls (click the camera window first):
    r  -> pick a new region
    f  -> switch to full-screen capture
    q  -> quit

Tip: move the camera window OUTSIDE your chosen region, otherwise the
screenshot will include the camera window itself.
"""

import os
import time
from datetime import datetime

import cv2
import mediapipe as mp
import mss
import numpy as np

# ---------- Settings you can tweak ----------
HOLD_SECONDS = 1.0
COOLDOWN_SECONDS = 3.0
# Save next to this script, no matter where you launch it from.
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
MAX_PREVIEW_WIDTH = 1280        # width of the picker preview (fits small screens)
# --------------------------------------------

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]
THUMB_TIP, THUMB_IP = 4, 3

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def count_fingers(hand_landmarks, handedness_label):
    """Return how many fingers are extended (0 to 5)."""
    lm = hand_landmarks.landmark
    count = 0
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if lm[tip].y < lm[pip].y:       # tip above joint = finger up
            count += 1
    if handedness_label == "Right":
        if lm[THUMB_TIP].x < lm[THUMB_IP].x:
            count += 1
    else:
        if lm[THUMB_TIP].x > lm[THUMB_IP].x:
            count += 1
    return count


def select_region(sct):
    """
    Show a still picture of the screen and let the user drag a rectangle.
    Returns a region dict for mss, or None if the user cancelled.
    """
    monitor = sct.monitors[1]                       # primary monitor
    shot = np.array(sct.grab(monitor))              # BGRA pixels
    full = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)

    # The screen may be bigger than the preview window, so shrink it for
    # picking and convert the chosen box back to real screen pixels.
    h, w = full.shape[:2]
    scale = min(1.0, MAX_PREVIEW_WIDTH / w)
    preview = cv2.resize(full, (int(w * scale), int(h * scale)))

    title = "Drag a box, then press ENTER (c = cancel)"
    x, y, rw, rh = cv2.selectROI(title, preview, showCrosshair=False)
    cv2.destroyWindow(title)

    if rw == 0 or rh == 0:                          # nothing selected
        return None

    return {
        "left": monitor["left"] + int(x / scale),
        "top": monitor["top"] + int(y / scale),
        "width": int(rw / scale),
        "height": int(rh / scale),
    }


def take_screenshot(sct, region):
    """Capture the region and save it as a PNG. Returns the file path."""
    img = np.array(sct.grab(region))
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    name = datetime.now().strftime("shot_%Y%m%d_%H%M%S.png")
    path = os.path.join(SAVE_DIR, name)
    cv2.imwrite(path, img)
    return path


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    with mss.mss() as sct:
        print("Pick the screen region to capture...")
        region = select_region(sct) or sct.monitors[1]   # fall back to full screen
        print("Capturing region:", region)

        hold_start = None
        last_snap = 0.0
        flash_until = 0.0

        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        ) as hands:

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                now = time.time()
                gesture_active = False

                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    label = result.multi_handedness[0].classification[0].label
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                    fingers = count_fingers(hand, label)
                    cv2.putText(frame, f"Fingers: {fingers}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    if fingers == 5 and now - last_snap > COOLDOWN_SECONDS:
                        gesture_active = True

                if gesture_active:
                    if hold_start is None:
                        hold_start = now
                    held = now - hold_start

                    progress = min(held / HOLD_SECONDS, 1.0)
                    h, w = frame.shape[:2]
                    cv2.rectangle(frame, (10, h - 30),
                                  (10 + int(200 * progress), h - 10), (0, 255, 255), -1)
                    cv2.rectangle(frame, (10, h - 30), (210, h - 10), (255, 255, 255), 2)

                    if held >= HOLD_SECONDS:
                        path = take_screenshot(sct, region)
                        print("Saved", path)
                        last_snap = now
                        flash_until = now + 0.15
                        hold_start = None
                else:
                    hold_start = None

                if now < flash_until:
                    frame[:] = (255, 255, 255)

                cv2.putText(frame, "r: new region | f: full screen | q: quit",
                            (10, frame.shape[0] - 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("Gesture Screenshot", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    new_region = select_region(sct)
                    if new_region:
                        region = new_region
                        print("New region:", region)
                    hold_start = None
                elif key == ord("f"):
                    region = sct.monitors[1]
                    print("Full screen selected")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()