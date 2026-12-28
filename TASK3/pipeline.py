"""Drowsiness detection pipeline (Task 3), shared by the GUI (gui.py) and the command line.

Models used
  * Face finder   : OpenCV Haar cascade from the emotion-detection training project
                    (weights/haarcascade_frontalface_default.xml). Finds every front-facing face.
  * Sleep model   : our trained YOLOv8n detector (weights/detector.pt), classes awake / sleepy.
  * Age model     : our trained MobileNetV2 regressor on UTKFace (weights/age_model.keras).

Per frame
  1. Faces are found with the cascade -> one person per face (this gives the people count).
  2. The sleep detector runs on the whole frame. A face takes the label of the detector box it sits
     in; if no box covers it, the detector is run on a widened crop around that face instead.
  3. Detector boxes that contain no face (for example a sleeper with the head down, which the
     cascade cannot see) are kept as extra people.
  4. Sleeping people get an age from the age model (face crops where there is a face, head-and-
     shoulders crops otherwise; several crops and mirrored copies, median value).
  5. Green box = awake, red box = sleeping, labelled "sleeping | ~34".

Video: people are followed from frame to frame so each person is counted once; the label and age
of a person are smoothed over time.

CLI:  python pipeline.py --source image_or_video [--conf 0.35]
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DETECTOR_WEIGHTS = ROOT / "weights" / "detector.pt"
AGE_WEIGHTS = ROOT / "weights" / "age_model.keras"
PERSON_WEIGHTS = ROOT / "weights" / "person_detector.pt"   # YOLOv8n pre-trained on COCO
FACE_CASCADE = ROOT / "weights" / "haarcascade_frontalface_default.xml"
RESULTS_DIR = ROOT / "results"

# A detector class counts as "sleeping" if its name contains one of these (the class is "sleepy").
SLEEP_KEYWORDS = ("sleep", "drows")
PREFER_SLEEPING = True     # if the detector gives both labels for the same person, keep "sleepy"
CROP_SLEEP_CONF = 0.60     # min confidence for "sleeping" when the label comes from a widened face crop

# face finder settings
FACE_SCALE = 1.2
FACE_NEIGHBORS = 6
FACE_MIN_FRAC = 0.06       # smallest face = 6% of the shorter image side (and at least 24 px)

# age model
AGE_INPUT = 128            # must match IMG in the age notebook
AGE_HISTORY = 15           # frames used to smooth one person's age (video)

# video
MIN_TRACK_FRAMES = 5       # a person must be seen in this many frames to be counted
LABEL_HISTORY = 9          # frames used to smooth awake/sleeping (video)
TRACK_MAX_MISSED = 15

GREEN = (0, 200, 0)        # BGR
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


@dataclass
class Person:
    box: tuple                 # x1, y1, x2, y2 (ints)
    label: str                 # "awake" / detector class name
    conf: float
    sleeping: bool
    age: int | None = None
    track_id: int | None = None
    source: str = "face"       # "face" (found by the cascade) or "body" (detector box only)
    anchor: tuple = (0.0, 0.0)   # head position, used for following people in video
    size: float = 1.0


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


# ---- geometry / cropping helpers -----------------------------------------------------
def _iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _contains(box, pt) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _area(b) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _near_face(det_box, face_box) -> bool:
    """True if det_box overlaps face_box or sits directly on its chin/neck."""
    if _iou(det_box, face_box) > 0.12:
        return True
    fx1, fy1, fx2, fy2 = face_box
    dx1, dy1, dx2, dy2 = det_box
    fw, fh = max(1, fx2 - fx1), max(1, fy2 - fy1)
    horiz = max(0, min(fx2, dx2) - max(fx1, dx1)) / max(1, min(fw, dx2 - dx1))
    in_neck_band = (fy1 - 0.2 * fh) <= dy1 <= (fy2 + 0.6 * fh)
    return horiz > 0.45 and in_neck_band


def _rotate(img, angle: float):
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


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


def face_age_crops(frame, box):
    """Tight and slightly looser crops around a face found by the cascade."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    out = []
    for pad in (0.15, 0.35):
        c = _crop(frame, x1 - w * pad, y1 - h * pad, x2 + w * pad, y2 + h * pad)
        if c is not None:
            out.append(c)
    return out


def body_age_crops(frame, box):
    """Crops for a detector box without a found face: the box can hold the whole upper body, so
    besides the full box we take head-and-shoulders squares at its top."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, s = (x1 + x2) / 2, min(bw, bh)
    specs = [
        (x1 - bw * 0.2, y1 - bh * 0.2, x2 + bw * 0.2, y2 + bh * 0.2),
        (cx - s * 0.575, y1 - s * 0.15, cx + s * 0.575, y1 + s * 1.0),
        (cx - s * 0.40, y1 - s * 0.05, cx + s * 0.40, y1 + s * 0.75),
    ]
    return [c for c in (_crop(frame, *sp) for sp in specs) if c is not None]


def person_region(face):
    """Widened region around a face (head and shoulders), used to ask the sleep detector."""
    x1, y1, x2, y2 = face
    w, h = x2 - x1, y2 - y1
    return x1 - 0.9 * w, y1 - 0.6 * h, x2 + 0.9 * w, y2 + 2.4 * h


# ---- following people from frame to frame (video) -------------------------------------
class _Tracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, people):
        pairs = []
        for p in people:
            for tid, t in self.tracks.items():
                d = float(np.hypot(p.anchor[0] - t["anchor"][0], p.anchor[1] - t["anchor"][1]))
                lim = 0.9 * max(p.size, t["size"])
                if d <= lim:
                    pairs.append((d / lim, id(p), p, tid))
        pairs.sort(key=lambda x: x[0])
        used_p, used_t = set(), set()
        for _, pid, p, tid in pairs:
            if pid in used_p or tid in used_t:
                continue
            used_p.add(pid); used_t.add(tid)
            p.track_id = tid
        for p in people:
            if p.track_id is None:
                p.track_id = self.next_id
                self.tracks[self.next_id] = {"anchor": p.anchor, "size": p.size, "missed": 0,
                                             "sleep": deque(maxlen=LABEL_HISTORY),
                                             "age": deque(maxlen=AGE_HISTORY)}
                self.next_id += 1
        seen = {p.track_id for p in people}
        for tid in list(self.tracks):
            t = self.tracks[tid]
            if tid in seen:
                p = next(q for q in people if q.track_id == tid)
                t["anchor"], t["size"], t["missed"] = p.anchor, p.size, 0
                t["sleep"].append(bool(p.sleeping))
                if p.sleeping and p.age is not None:
                    t["age"].append(p.age)
                # smooth: sleeping if most recent frames said sleeping; age = median of recent ages
                p.sleeping = sum(t["sleep"]) * 2 >= len(t["sleep"]) if len(t["sleep"]) >= 3 else p.sleeping
                if p.sleeping:
                    p.label = p.label if is_sleeping_name(p.label) else "sleepy"
                    if t["age"]:
                        p.age = int(round(float(np.median(t["age"]))))
                else:
                    p.label, p.age = "awake", None
            else:
                t["missed"] += 1
                if t["missed"] > TRACK_MAX_MISSED:
                    del self.tracks[tid]


class Analyzer:
    def __init__(self, detector_path=DETECTOR_WEIGHTS, age_path=AGE_WEIGHTS,
                 face_path=FACE_CASCADE, conf: float = 0.35, imgsz: int = 640):
        from ultralytics import YOLO

        detector_path = Path(detector_path)
        if not detector_path.exists():
            raise FileNotFoundError(f"Detector weights not found: {detector_path}")
        self.detector = YOLO(str(detector_path))
        self.names = self.detector.names
        self.person_detector = YOLO(str(PERSON_WEIGHTS))
        self.conf = conf
        self.imgsz = imgsz

        # Run one dummy inference BEFORE TensorFlow is loaded. On some installs, loading
        # TensorFlow first and then running PyTorch crashes with an LLVM "registered more
        # than once" error; this order avoids it.
        self.detector.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, verbose=False)

        self.face_error = None
        self.cascade = None
        try:
            ctor = getattr(cv2, "CascadeClassifier", None) or getattr(getattr(cv2, "xobjdetect", None), "CascadeClassifier", None)
            if ctor is None:
                raise AttributeError("this OpenCV has no CascadeClassifier")
            path = Path(face_path)
            if not path.exists():
                path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            cascade = ctor(str(path))
            if cascade.empty():
                raise FileNotFoundError(f"face cascade file not found or invalid: {path}")
            self.cascade = cascade
        except Exception as e:
            self.face_error = (
                f"Face finder is not available ({e}). Only the sleep detector boxes will be used, "
                f"so people it cannot see are missed.\n\nOpenCV in use: {getattr(cv2, '__version__', '?')} "
                f"at {getattr(cv2, '__file__', '?')}\n\nFix: run\n"
                "pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python\n"
                'pip install "opencv-contrib-python<5"')

        self.age_model = None
        self.age_error = None
        if Path(age_path).exists():
            try:
                import keras
                self.age_model = keras.models.load_model(str(age_path), compile=False)
            except Exception as e:  # keep going without ages
                self.age_error = f"Age model failed to load: {e}"
        else:
            self.age_error = f"Age model not found: {age_path}"

        self._tracker = _Tracker()

    def reset_tracking(self):
        self._tracker = _Tracker()

    # ---- detection ----------------------------------------------------------
    def _faces(self, frame):
        if self.cascade is None:
            return []
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        m = max(24, int(FACE_MIN_FRAC * min(g.shape)))
        f = self.cascade.detectMultiScale(g, FACE_SCALE, FACE_NEIGHBORS, minSize=(m, m))
        return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in f]

    def _read(self, r, dx=0, dy=0):
        dets = []
        if r.boxes is not None and len(r.boxes):
            for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                name = str(self.names[int(k)])
                dets.append({"box": (int(b[0]) + dx, int(b[1]) + dy, int(b[2]) + dx, int(b[3]) + dy),
                             "name": name, "conf": float(c), "sleeping": is_sleeping_name(name)})
        return dets

    @staticmethod
    def _merge(dets):
        """The detector can give two labels to one person. Keep one box per person."""
        keep = []
        for d in sorted(dets, key=lambda d: -d["conf"]):
            dup = None
            for i, k in enumerate(keep):
                small = min(_area(d["box"]), _area(k["box"]))
                inter = _area((max(d["box"][0], k["box"][0]), max(d["box"][1], k["box"][1]),
                               min(d["box"][2], k["box"][2]), min(d["box"][3], k["box"][3])))
                if _iou(d["box"], k["box"]) > 0.5 or (small > 0 and inter / small > 0.85):
                    dup = i
                    break
            if dup is None:
                keep.append(d)
            elif (
                PREFER_SLEEPING
                and d["sleeping"]
                and not keep[dup]["sleeping"]
                and d["conf"] >= keep[dup]["conf"] - 0.15
            ):
                keep[dup] = d
        return keep

    def _label_from_crops(self, frame, faces):
        """For faces that no detector box covers: ask the detector on a widened crop."""
        out = []
        crops, offs = [], []
        for f in faces:
            x1, y1, x2, y2 = (int(round(v)) for v in person_region(f))
            c = _crop(frame, x1, y1, x2, y2)
            crops.append(c if c is not None else np.zeros((64, 64, 3), np.uint8))
            offs.append((x1, y1))
        if not crops:
            return out
        results = self.detector.predict(
            crops, conf=0.30, imgsz=self.imgsz, agnostic_nms=True, verbose=False
        )
        for f, (ox, oy), r in zip(faces, offs, results):
            cen = ((f[0] + f[2]) / 2, (f[1] + f[3]) / 2)
            dets = self._merge(self._read(r, ox, oy))
            inside = [d for d in dets if _contains(d["box"], cen)] or dets
            best = max(inside, key=lambda d: d["conf"]) if inside else None
            # a widened crop is not what the detector was trained on, so "sleeping" must be confident
            if best is not None and best["sleeping"] and best["conf"] < CROP_SLEEP_CONF:
                best = None
            out.append(best)
        return out

    def _missed_people(self, frame, people):
        """People missed by face/sleep boxes (e.g. closed eyes or tilted heads): find them with
        the person detector, then ask the sleep detector on head-focused and rotated crops."""
        h_img, w_img = frame.shape[:2]
        r = self.person_detector.predict(frame, conf=0.45, classes=[0], imgsz=self.imgsz, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []

        extra = []
        for xyxy in r.boxes.xyxy.cpu().numpy():
            box = tuple(int(v) for v in xyxy)
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            covered = False
            for p in people:
                a, b, c, d = p.box
                head = ((a + c) / 2, (b + d) / 2) if p.source == "face" else ((a + c) / 2, b + 0.25 * (d - b))
                covered = covered or _contains(box, head) or _iou(box, p.box) > 0.35
            if covered:
                continue

            # Head-and-shoulders crop (top 65% of person box, slightly padded) + tilted retries
            hx1, hy1 = int(round(x1 - 0.1 * bw)), int(round(y1 - 0.1 * bh))
            hx2, hy2 = int(round(x2 + 0.1 * bw)), int(round(y1 + 0.65 * bh))
            head_crop = _crop(frame, hx1, hy1, hx2, hy2)
            full_crop = _crop(frame, x1, y1, x2, y2)
            if head_crop is None and full_crop is None:
                continue

            views = []
            if head_crop is not None:
                views.append((head_crop, (hx1, hy1), True))
                views.append((_rotate(head_crop, -30), None, False))
                views.append((_rotate(head_crop, 30), None, False))
            if full_crop is not None:
                views.append((full_crop, (x1, y1), True))

            results = self.detector.predict(
                [v[0] for v in views], conf=0.25, imgsz=self.imgsz, agnostic_nms=True, verbose=False
            )

            best_sleep, best_awake = None, None
            tight_box, tight_conf = None, -1.0
            for (_, offset, can_map), res in zip(views, results):
                dx, dy = offset if offset is not None else (0, 0)
                for d in self._merge(self._read(res, dx, dy)):
                    if d["sleeping"]:
                        if best_sleep is None or d["conf"] > best_sleep["conf"]:
                            best_sleep = d
                        if can_map and d["conf"] > tight_conf:
                            bx1, by1, bx2, by2 = d["box"]
                            tight_box = (max(0, bx1), max(0, by1), min(w_img, bx2), min(h_img, by2))
                            tight_conf = d["conf"]
                    else:
                        if best_awake is None or d["conf"] > best_awake["conf"]:
                            best_awake = d

            if best_sleep is not None and (
                best_awake is None or best_sleep["conf"] >= best_awake["conf"] - 0.10
            ):
                draw_box = tight_box if tight_box is not None else box
                extra.append(Person(draw_box, best_sleep["name"], best_sleep["conf"], True, source="body"))
            else:
                extra.append(Person(box, "awake", best_awake["conf"] if best_awake else 0.0, False, source="body"))
        return extra

    def _predict_ages(self, frame, sleepers):
        if self.age_model is None or not sleepers:
            return
        batch, owner = [], []
        for i, p in enumerate(sleepers):
            crops = face_age_crops(frame, p.box) if p.source == "face" else body_age_crops(frame, p.box)
            for c in crops:
                rgb = cv2.cvtColor(cv2.resize(c, (AGE_INPUT, AGE_INPUT)), cv2.COLOR_BGR2RGB).astype("float32")
                batch += [rgb, rgb[:, ::-1]]            # plus a mirrored copy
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
        faces = self._faces(frame)
        r = self.detector.predict(
            frame, conf=self.conf, imgsz=self.imgsz, agnostic_nms=True, verbose=False
        )[0]
        dets = self._merge(self._read(r))

        people, need_crop = [], []
        for f in faces:
            eye_pt = ((f[0] + f[2]) / 2, f[1] + 0.35 * (f[3] - f[1]))
            fa = max(1, _area(f))
            # a detector box that belongs to this face (not a huge box around a whole group)
            mine = [d for d in dets if _contains(d["box"], eye_pt) and _area(d["box"]) <= 12 * fa]
            if mine:
                d = max(mine, key=lambda d: (d["sleeping"] and PREFER_SLEEPING, d["conf"]))
                people.append(Person(f, d["name"], d["conf"], d["sleeping"], source="face"))
            else:
                p = Person(f, "awake", 0.0, False, source="face")
                people.append(p); need_crop.append(p)
        for p, d in zip(need_crop, self._label_from_crops(frame, [p.box for p in need_crop])):
            if d is not None:
                p.label, p.conf, p.sleeping = d["name"], d["conf"], d["sleeping"]

        # detector boxes with no face inside (e.g. a sleeper whose head is down): extra people
        for d in dets:
            if not any(
                _contains(d["box"], ((f[0] + f[2]) / 2, (f[1] + f[3]) / 2)) or _near_face(d["box"], f)
                for f in faces
            ):
                people.append(Person(d["box"], d["name"], d["conf"], d["sleeping"], source="body"))

        people += self._missed_people(frame, people)

        for p in people:
            x1, y1, x2, y2 = p.box
            if p.source == "face":
                p.anchor, p.size = ((x1 + x2) / 2, (y1 + y2) / 2), float(x2 - x1)
            else:
                s = float(min(x2 - x1, y2 - y1))
                p.anchor, p.size = ((x1 + x2) / 2, y1 + 0.3 * s), s * 0.8

        self._predict_ages(frame, [p for p in people if p.sleeping])
        if track:
            self._tracker.update(people)
        people.sort(key=lambda p: (p.box[0], p.box[1]))
        return FrameResult(people)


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
    for msg in (an.face_error, an.age_error):
        if msg:
            print("WARNING:", msg)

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
