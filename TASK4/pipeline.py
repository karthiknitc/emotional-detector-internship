"""Nationality + emotion pipeline (Task 4), shared by gui.py and the command line.

Models used
  * Face finder : OpenCV Haar cascade from the emotion-detection training project.
  * Emotion     : the training project's own model (../model_weights1.h5).
  * Nationality : MobileNetV2 classifier trained on UTKFace (weights/nationality_model.keras).
  * Age         : the age model trained for Task 3 (../TASK3/weights/age_model.keras).
  * Dress colour: dominant colour (k-means) of the area below the face.

Nationality is only an estimate from facial appearance, see README.md.

CLI:  python pipeline.py --source photo.jpg
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EMOTION_WEIGHTS = ROOT / "model_weights1.h5"
FACE_CASCADE = ROOT / "haarcascade_frontalface_default.xml"
AGE_WEIGHTS = ROOT / "TASK3" / "weights" / "age_model.keras"
NATIONALITY_WEIGHTS = HERE / "weights" / "nationality_model.keras"

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
NATIONALITIES = ["Indian", "United States", "African", "Other"]   # same order as the notebook
IMG = 128                                                         # nationality / age input size

# which extra details each nationality gets (emotion is always shown)
RULES = {
    "Indian": ("age", "dress"),
    "United States": ("age",),
    "African": ("dress",),
    "Other": (),
}


@dataclass
class Person:
    box: tuple                      # x1, y1, x2, y2
    nationality: str
    confidence: float
    emotion: str
    age: int | None = None          # filled only when the rules ask for it
    dress: str | None = None        # filled only when the rules ask for it

    def lines(self):
        out = [f"Nationality (estimated): {self.nationality} ({self.confidence:.0%})",
               f"Emotion: {self.emotion}"]
        if self.age is not None:
            out.append(f"Age: about {self.age}")
        if self.dress is not None:
            out.append(f"Dress colour: {self.dress}")
        return out


def load_emotion_model(weights=EMOTION_WEIGHTS):
    """Same architecture as in Task 1; rebuilt in code so it loads on current Keras."""
    from keras import Model, layers

    inp = layers.Input((48, 48, 1))
    x = inp
    for filters, k in ((64, 3), (128, 5), (512, 3), (512, 3)):
        x = layers.Conv2D(filters, k, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)
    for units in (256, 512):
        x = layers.Dense(units)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.25)(x)
    model = Model(inp, layers.Dense(7, activation="softmax")(x))
    model.load_weights(str(weights))
    return model


def colour_name(bgr) -> str:
    h, s, v = (int(c) for c in cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0])
    if v < 50:
        return "Black"
    if s < 28:
        return "White" if v > 160 else "Grey"
    if h < 8 or h >= 170:
        return "Pink" if s < 140 and v > 170 else ("Maroon" if v < 140 else "Red")
    if h < 22:
        return "Brown" if v < 160 else "Orange"
    if h < 35:
        return "Yellow"
    if h < 85:
        return "Green"
    if h < 130:
        return "Navy blue" if v < 120 else "Blue"
    if h < 150:
        return "Purple"
    return "Pink"


def dress_colour(frame, box) -> str:
    """Main colour of the chest area under the face."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = frame.shape[:2]
    cx = (x1 + x2) / 2
    top, bottom = int(y2 + 0.3 * h), min(H, int(y2 + 1.0 * h))
    left, right = max(0, int(cx - 0.6 * w)), min(W, int(cx + 0.6 * w))
    if bottom - top < 0.25 * h or right <= left:
        return "Not visible"
    px = cv2.resize(frame[top:bottom, left:right], (60, 60)).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(px, 3, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    main = centres[np.bincount(labels.ravel(), minlength=3).argmax()]
    return colour_name(main.astype(np.uint8))


def _face_crop(frame, box, pad):
    """Square face crop with padding; parts outside the image are black."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = int(x1 - w * pad), int(x2 + w * pad)
    y1, y2 = int(y1 - h * pad), int(y2 + h * pad)
    out = np.zeros((y2 - y1, x2 - x1, 3), np.uint8)
    H, W = frame.shape[:2]
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    out[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = frame[sy1:sy2, sx1:sx2]
    rgb = cv2.cvtColor(cv2.resize(out, (IMG, IMG)), cv2.COLOR_BGR2RGB)
    return rgb.astype("float32")


class Analyzer:
    def __init__(self):
        import keras

        needed = {
            "Face cascade": FACE_CASCADE,
            "Emotion weights": EMOTION_WEIGHTS,
            "Age model (Task 3)": AGE_WEIGHTS,
            "Nationality model (train it with notebooks/nationality_model_utkface.ipynb)": NATIONALITY_WEIGHTS,
        }
        missing = [f"{name}: {path}" for name, path in needed.items() if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing files:\n" + "\n".join(missing))
        self.cascade = cv2.CascadeClassifier(str(FACE_CASCADE))
        self.emotion_model = load_emotion_model()
        self.age_model = keras.models.load_model(str(AGE_WEIGHTS), compile=False)
        self.nationality_model = keras.models.load_model(str(NATIONALITY_WEIGHTS), compile=False)

    def faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = self.cascade.detectMultiScale(gray, 1.2, 6, minSize=(40, 40))
        return sorted((int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in found)

    def _nationality(self, frame, box):
        crop = _face_crop(frame, box, 0.2)
        probs = np.asarray(self.nationality_model(np.stack([crop, crop[:, ::-1]]), training=False)).mean(axis=0)
        k = int(probs.argmax())
        return NATIONALITIES[k], float(probs[k])

    def _emotion(self, frame, box):
        x1, y1, x2, y2 = box
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(gray, (48, 48)).astype("float32")     # 0-255, as in training
        probs = np.asarray(self.emotion_model(roi[None, :, :, None], training=False))[0]
        return EMOTIONS[int(probs.argmax())]

    def _age(self, frame, box):
        batch = []
        for pad in (0.15, 0.35):
            crop = _face_crop(frame, box, pad)
            batch += [crop, crop[:, ::-1]]
        preds = np.asarray(self.age_model(np.stack(batch), training=False)).ravel()
        return int(round(float(np.clip(np.median(preds), 1, 90))))

    def process(self, frame):
        people = []
        for box in self.faces(frame):
            nationality, conf = self._nationality(frame, box)
            person = Person(box, nationality, conf, self._emotion(frame, box))
            if "age" in RULES[nationality]:
                person.age = self._age(frame, box)
            if "dress" in RULES[nationality]:
                person.dress = dress_colour(frame, box)
            people.append(person)
        return people


def draw(frame, people):
    out = frame.copy()
    thick = max(2, out.shape[1] // 400)
    scale = max(0.6, out.shape[1] / 1000)
    for i, p in enumerate(people, 1):
        x1, y1, x2, y2 = p.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), thick)
        cv2.putText(out, str(i), (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 200, 0), thick, cv2.LINE_AA)
    return out


def report(people) -> str:
    if not people:
        return "No face found. Use a clear, front-facing photo."
    return "\n\n".join(f"Person {i}\n" + "\n".join(p.lines()) for i, p in enumerate(people, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    args = ap.parse_args()
    frame = cv2.imread(args.source)
    if frame is None:
        raise SystemExit(f"Cannot read image: {args.source}")
    people = Analyzer().process(frame)
    print(report(people))
    out = HERE / "results" / f"{Path(args.source).stem}_result.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), draw(frame, people))
    print("Saved", out)


if __name__ == "__main__":
    main()
