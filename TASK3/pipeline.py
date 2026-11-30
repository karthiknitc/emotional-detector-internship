"""Detection + age estimation core, shared by the GUI (gui.py) and the command line.

Per frame:
  1. YOLOv8 detector finds every person and labels them awake / sleepy.
  2. For every sleeping person, several crops of the box are taken (full box, head-and-shoulders
     squares, mirrored copies) and the age model's median prediction is used.
  3. Boxes are drawn: green = awake, red = sleeping, labelled "sleeping | ~34".

Video: people are tracked (ByteTrack) so each person is counted once, and each person's age is
smoothed over time. If tracking is unavailable, the summary falls back to the busiest frame.

CLI:  python pipeline.py --source image_or_video [--conf 0.35]
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DETECTOR_WEIGHTS = ROOT / "weights" / "detector.pt"
AGE_WEIGHTS = ROOT / "weights" / "age_model.keras"
RESULTS_DIR = ROOT / "results"

# A detector class counts as "sleeping" if its name contains one of these (class is "sleepy").
SLEEP_KEYWORDS = ("sleep", "drows")

AGE_INPUT = 128         # must match IMG in the age notebook
FACE_PAD = 0.20         # margin around the box for the full-box crop
AGE_HISTORY = 15        # frames used to smooth one tracked person's age (video)
MIN_TRACK_FRAMES = 5    # a tracked person must appear in this many frames to be counted (video)

GREEN = (0, 200, 0)     # BGR
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


@dataclass
class Person:
    box: tuple                 # x1, y1, x2, y2 (ints)
    label: str                 # detector class name
    conf: float
    sleeping: bool
    age: int | None = None
    track_id: int | None = None


@dataclass
class FrameResult:
    people: list = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.people)

    @property
    def sleeping_count(self) -> int:
        return sum(p.sleeping for p in self.people)

    @property
    def sleeping_ages(self) -> list:
        return [p.age for p in self.people if p.sleeping and p.age is not None]


def is_sleeping_name(name: str) -> bool:
    name = name.lower()
    return any(k in name for k in SLEEP_KEYWORDS)


def ages_text(ages) -> str:
    return ", ".join(f"~{a}" for a in ages) if ages else "-"


def image_summary(res: FrameResult) -> str:
    return (
        f"Total people: {res.total}\n"
        f"Awake: {res.total - res.sleeping_count}\n"
        f"Sleeping: {res.sleeping_count}\n"
        f"Age of sleeping people: {ages_text(res.sleeping_ages)}"
    )


# ---- cropping helpers -----------------------------------------------------------
def _crop(frame, x1, y1, x2, y2):
    """Crop a region that may extend past the frame; the missing part is filled black."""
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    h, w = frame.shape[:2]
    out = np.zeros((y2 - y1, x2 - x1, 3), np.uint8)
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if sx2 <= sx1 or sy2 <= sy1:
        return None
    out[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = frame[sy1:sy2, sx1:sx2]
    return out


def age_crops(frame, box):
    """Crops of one person for the age model (BGR). Some detector boxes contain the whole
    upper body, so besides the full box we also take head-and-shoulders squares at the top."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    s = min(bw, bh)
    pad = FACE_PAD
    specs = [
        (x1 - bw * pad, y1 - bh * pad, x2 + bw * pad, y2 + bh * pad),                    # full box
        (cx - s * 0.575, y1 - s * 0.15, cx + s * 0.575, y1 + s * 1.0),                   # top square
        (cx - s * 0.40, y1 - s * 0.05, cx + s * 0.40, y1 + s * 0.75),                    # tighter head
    ]
    crops = [c for c in (_crop(frame, *sp) for sp in specs) if c is not None]
    return crops


class Analyzer:
    def __init__(self, detector_path=DETECTOR_WEIGHTS, age_path=AGE_WEIGHTS,
                 conf: float = 0.35, imgsz: int = 640):
        from ultralytics import YOLO

        detector_path = Path(detector_path)
        if not detector_path.exists():
            raise FileNotFoundError(f"Detector weights not found: {detector_path}")
        self.detector = YOLO(str(detector_path))
        self.names = self.detector.names
        self.conf = conf
        self.imgsz = imgsz

        # Run one dummy inference BEFORE TensorFlow is loaded. On some installs, loading
        # TensorFlow first and then running PyTorch crashes with an LLVM "registered more
        # than once" error; this order avoids it.
        self.detector.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, verbose=False)

        self.age_model = None
        self.age_error = None
        if Path(age_path).exists():
            try:
                from tensorflow import keras
                self.age_model = keras.models.load_model(str(age_path), compile=False)
            except Exception as e:  # keep going without ages
                self.age_error = f"Age model failed to load: {e}"
        else:
            self.age_error = f"Age model not found: {age_path}"

        self._age_hist = defaultdict(lambda: deque(maxlen=AGE_HISTORY))
        self._tracking_ok = True
        self._tracker_active = False

    def reset_tracking(self):
        self._age_hist.clear()
        self._tracking_ok = True
        self._drop_tracker()

    def _drop_tracker(self):
        try:  # forget tracker state so the next video / image starts clean
            self.detector.predictor = None
        except Exception:
            pass
        self._tracker_active = False

    # ---- inference -------------------------------------------------------
    def _detect(self, frame, track: bool):
        if track and self._tracking_ok:
            try:
                r = self.detector.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz,
                                        tracker="bytetrack.yaml", verbose=False)[0]
                self._tracker_active = True
                return r
            except Exception:
                self._tracking_ok = False      # e.g. tracker dependency missing: plain detection
                self._drop_tracker()
        if self._tracker_active:               # leaving video mode: don't reuse the tracker
            self._drop_tracker()
        return self.detector.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]

    def _predict_ages(self, frame, sleepers):
        if self.age_model is None or not sleepers:
            return
        batch, owner = [], []
        for i, p in enumerate(sleepers):
            for c in age_crops(frame, p.box):
                rgb = cv2.cvtColor(cv2.resize(c, (AGE_INPUT, AGE_INPUT)), cv2.COLOR_BGR2RGB).astype("float32")
                batch.append(rgb)
                batch.append(rgb[:, ::-1])      # mirrored copy
                owner += [i, i]
        if not batch:
            return
        preds = np.asarray(self.age_model(np.stack(batch), training=False)).ravel()
        owner = np.asarray(owner)
        for i, p in enumerate(sleepers):
            v = preds[owner == i]
            if len(v):
                p.age = int(round(float(np.clip(np.median(v), 1, 90))))

    def process(self, frame, track: bool = False) -> FrameResult:
        r = self._detect(frame, track)
        result = FrameResult()
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id.cpu().numpy().astype(int) if (track and r.boxes.id is not None) else None
            for i, (b, c, k) in enumerate(zip(xyxy, confs, clss)):
                name = str(self.names[k])
                result.people.append(Person(tuple(int(v) for v in b), name, float(c),
                                            is_sleeping_name(name),
                                            track_id=int(ids[i]) if ids is not None else None))

        self._predict_ages(frame, [p for p in result.people if p.sleeping])

        # video: smooth each tracked person's age over recent frames
        for p in result.people:
            if p.sleeping and p.age is not None and p.track_id is not None:
                hist = self._age_hist[p.track_id]
                hist.append(p.age)
                p.age = int(round(float(np.median(hist))))
        return result


# ---- drawing --------------------------------------------------------------
def _label(img, text, x, y, color, scale):
    th = max(1, int(scale * 2))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    top = max(0, y - tht - base - 4)
    cv2.rectangle(img, (x, top), (x + tw + 6, top + tht + base + 4), color, -1)
    cv2.putText(img, text, (x + 3, top + tht + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, th, cv2.LINE_AA)


def draw(frame, res: FrameResult):
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.5, min(1.2, w / 1000))
    thick = max(2, int(w / 400))
    for p in res.people:
        x1, y1, x2, y2 = p.box
        color = RED if p.sleeping else GREEN
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        if p.sleeping:
            text = f"sleeping | ~{p.age}" if p.age is not None else "sleeping"
        else:
            text = "awake"
        _label(out, text, x1, y1, color, scale)

    banner = f"People: {res.total}   Sleeping: {res.sleeping_count}"
    (tw, tht), base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(out, (0, 0), (tw + 16, tht + base + 14), BLACK, -1)
    cv2.putText(out, banner, (8, tht + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 2, cv2.LINE_AA)
    return out


# ---- video summary ----------------------------------------------------------
@dataclass
class VideoSummary:
    frames: int = 0
    max_people: int = 0
    peak_sleeping: int = 0
    peak_frame: int = 0
    peak_ages: list = field(default_factory=list)
    tracks: dict = field(default_factory=dict)     # track id -> frames / sleeping frames / ages

    def update(self, res: FrameResult):
        self.frames += 1
        self.max_people = max(self.max_people, res.total)
        if res.sleeping_count > self.peak_sleeping:
            self.peak_sleeping = res.sleeping_count
            self.peak_frame = self.frames
            self.peak_ages = list(res.sleeping_ages)
        for p in res.people:
            if p.track_id is None:
                continue
            t = self.tracks.setdefault(p.track_id, {"frames": 0, "sleep": 0, "ages": []})
            t["frames"] += 1
            if p.sleeping:
                t["sleep"] += 1
                if p.age is not None:
                    t["ages"].append(p.age)

    def _people(self):
        return [t for t in self.tracks.values() if t["frames"] >= MIN_TRACK_FRAMES]

    def counts(self):
        """(total people, sleeping people, ages of sleeping people), each person counted once."""
        people = self._people()
        sleepers = [t for t in people if t["sleep"] / t["frames"] >= 0.5]
        ages = sorted(int(round(float(np.median(t["ages"])))) for t in sleepers if t["ages"])
        return len(people), len(sleepers), ages

    def text(self) -> str:
        if self._people():
            total, n_sleep, ages = self.counts()
            return (
                f"Frames processed: {self.frames}\n"
                f"Total people (tracked): {total}\n"
                f"Sleeping: {n_sleep}\n"
                f"Age of sleeping people: {ages_text(ages)}\n"
                f"Most people in one frame: {self.max_people}"
            )
        return (
            f"Frames processed: {self.frames}\n"
            f"Most people in one frame: {self.max_people}\n"
            f"Most sleeping in one frame: {self.peak_sleeping}"
            + (f" (frame {self.peak_frame})" if self.peak_sleeping else "") + "\n"
            f"Age of sleeping people at that frame: {ages_text(self.peak_ages)}"
        )


# ---- CLI ----------------------------------------------------------------------
def _run_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    src = Path(args.source)
    RESULTS_DIR.mkdir(exist_ok=True)
    an = Analyzer(conf=args.conf)
    if an.age_error:
        print("WARNING:", an.age_error)

    if src.suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(str(src))
        if frame is None:
            raise SystemExit(f"Cannot read image: {src}")
        res = an.process(frame)
        out_path = RESULTS_DIR / f"{src.stem}_result.jpg"
        cv2.imwrite(str(out_path), draw(frame, res))
        print(image_summary(res)); print("Saved", out_path)
    else:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        out_path = RESULTS_DIR / f"{src.stem}_result.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        an.reset_tracking()
        summary = VideoSummary()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = an.process(frame, track=True)
            summary.update(res)
            writer.write(draw(frame, res))
        cap.release(); writer.release()
        print(summary.text()); print("Saved", out_path)


if __name__ == "__main__":
    _run_cli()
