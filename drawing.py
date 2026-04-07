import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = "hand_landmarker.task"

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0

def fingers_up(hand_landmarks):
    fingers = []

    # Index
    fingers.append(hand_landmarks[8].y < hand_landmarks[6].y)
    # Middle
    fingers.append(hand_landmarks[12].y < hand_landmarks[10].y)
    # Ring
    fingers.append(hand_landmarks[16].y < hand_landmarks[14].y)
    # Pinky
    fingers.append(hand_landmarks[20].y < hand_landmarks[18].y)

    return fingers  # [index, middle, ring, pinky]

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # MIRROR IMAGE
        frame = cv2.flip(frame, 1)

        if canvas is None:
            canvas = np.zeros_like(frame)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        results = landmarker.detect_for_video(
            mp_image,
            int(cap.get(cv2.CAP_PROP_POS_MSEC))
        )

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                h, w, _ = frame.shape

                x = int(hand_landmarks[8].x * w)
                y = int(hand_landmarks[8].y * h)

                fingers = fingers_up(hand_landmarks)

                # DRAW MODE → Only index up
                if fingers[0] and not any(fingers[1:]):
                    cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y

                    cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 0), 5)
                    prev_x, prev_y = x, y

                # ERASER MODE → Index + Middle up
                elif fingers[0] and fingers[1]:
                    cv2.circle(frame, (x, y), 12, (0, 0, 255), -1)

                    cv2.line(canvas, (x, y), (x, y), (0, 0, 0), 40)

                    prev_x, prev_y = 0, 0

                # CLEAR SCREEN → All fingers up
                elif all(fingers):
                    canvas = np.zeros_like(frame)
                    prev_x, prev_y = 0, 0

                else:
                    prev_x, prev_y = 0, 0

        frame = cv2.add(frame, canvas)

        cv2.imshow("Air Drawing", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

cap.release()
cv2.destroyAllWindows()