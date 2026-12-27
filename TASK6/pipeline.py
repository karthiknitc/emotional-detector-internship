"""Car colour detection and counting at a traffic signal (Task 6).

  * Cars and people : YOLOv8n pre-trained on COCO (downloaded on first run).
  * Car colour      : our MobileNetV2 classifier trained on VCoR (weights/colour_model.keras).

Red box = blue car, blue box = car of any other colour, green box = person.

CLI:  python pipeline.py --source traffic.jpg
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
COLOUR_MODEL = HERE / "weights" / "colour_model.keras"
CLASSES_FILE = HERE / "weights" / "colour_classes.json"
IMG = 160                       # must match the notebook
PERSON, CAR = 0, 2              # COCO class ids

RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 200, 0)    # BGR


def box_colour(car_colour: str):
    return RED if car_colour.lower() == "blue" else BLUE


class Analyzer:
    def __init__(self, conf: float = 0.35):
        missing = [str(p) for p in (COLOUR_MODEL, CLASSES_FILE) if not p.exists()]
        if missing:
            raise FileNotFoundError("Train the colour model first (see notebooks/). Missing:\n" + "\n".join(missing))
        from ultralytics import YOLO

        self.conf = conf
        self.detector = YOLO(str(HERE / "weights" / "yolov8n.pt"))
        # run PyTorch once before TensorFlow is imported (same crash workaround as Task 3)
        self.detector.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, verbose=False)
        import keras

        self.model = keras.models.load_model(str(COLOUR_MODEL), compile=False)
        self.classes = json.loads(CLASSES_FILE.read_text())

    def colours(self, crops):
        if not crops:
            return []
        batch = np.stack([cv2.cvtColor(cv2.resize(c, (IMG, IMG)), cv2.COLOR_BGR2RGB) for c in crops]).astype("float32")
        probs = np.asarray(self.model(batch, training=False))
        return [self.classes[int(i)] for i in probs.argmax(axis=1)]

    def process(self, frame):
        """Return (cars as [(box, colour)], people as [box])."""
        r = self.detector.predict(frame, conf=self.conf, classes=[PERSON, CAR], imgsz=960, verbose=False)[0]
        cars, people = [], []
        for xyxy, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            box = tuple(int(v) for v in xyxy)
            (cars if int(k) == CAR else people).append(box)
        names = self.colours([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in cars])
        return list(zip(cars, names)), people


def draw(frame, cars, people):
    out = frame.copy()
    thick = max(2, out.shape[1] // 500)
    scale = max(0.5, out.shape[1] / 1600)
    items = [(box, colour, box_colour(colour)) for box, colour in cars] + [(box, "person", GREEN) for box in people]
    for (x1, y1, x2, y2), text, bgr in items:
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr, thick)
        cv2.putText(out, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, scale, bgr, thick, cv2.LINE_AA)
    return out


def summary(cars, people) -> str:
    counts = Counter(colour for _, colour in cars)
    blue = sum(n for colour, n in counts.items() if colour.lower() == "blue")
    lines = [f"Total cars: {len(cars)}", f"Blue cars: {blue}", f"Other cars: {len(cars) - blue}"]
    if people:
        lines.append(f"People: {len(people)}")
    if counts:
        lines += ["", "By colour:"] + [f"  {colour}: {n}" for colour, n in counts.most_common()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    args = ap.parse_args()
    frame = cv2.imread(args.source)
    if frame is None:
        raise SystemExit(f"Cannot read image: {args.source}")
    cars, people = Analyzer().process(frame)
    print(summary(cars, people))
    out = HERE / "results" / f"{Path(args.source).stem}_result.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), draw(frame, cars, people))
    print("Saved", out)


if __name__ == "__main__":
    main()
