"""Shared code for Task 5: hand landmarks, features, word list and the time window."""
import urllib.request
from datetime import datetime, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE / "data" / "landmarks.csv"
MODEL_FILE = HERE / "weights" / "sign_model.joblib"
HAND_TASK = HERE / "weights" / "hand_landmarker.task"
HAND_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/latest/hand_landmarker.task")

# Change these before collecting data if you want other words (keys 1-9 in collect.py).
WORDS = ["Hello", "I love you", "Yes", "No", "Good", "Peace"]

START, END = time(18, 0), time(22, 0)        # the app works from 6 PM to 10 PM

LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def is_open(now=None) -> bool:
    now = now or datetime.now().time()
    return START <= now < END


class HandTracker:
    """MediaPipe hand landmarker: returns the 21 points of one hand, in pixels."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not HAND_TASK.exists():
            HAND_TASK.parent.mkdir(exist_ok=True)
            part = HAND_TASK.with_suffix(".part")
            urllib.request.urlretrieve(HAND_TASK_URL, part)     # first run only
            part.replace(HAND_TASK)
        self.mp = mp
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=HAND_TASK.read_bytes()), num_hands=1))

    def find(self, frame_bgr):
        """Return (points 21x3, is_left_label) or None."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in result.hand_landmarks[0]], dtype=np.float32)
        return pts, result.handedness[0][0].category_name == "Left"


def features(pts, is_left) -> np.ndarray:
    """63 numbers that do not depend on where the hand is, how big it is, or which hand it is."""
    rel = pts - pts[0]                      # wrist at the origin
    if is_left:
        rel[:, 0] = -rel[:, 0]              # mirror so both hands look alike
    scale = np.linalg.norm(rel[:, :2], axis=1).max()
    return (rel / max(float(scale), 1e-6)).ravel()


def draw_hand(frame, pts):
    xy = pts[:, :2].astype(int)
    for a, b in LINKS:
        cv2.line(frame, tuple(map(int, xy[a])), tuple(map(int, xy[b])), (0, 200, 0), 2)
    for p in xy:
        cv2.circle(frame, tuple(map(int, p)), 4, (0, 0, 255), -1)
