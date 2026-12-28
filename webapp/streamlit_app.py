"""Web version of the project (Streamlit). Run from the repository root:
    streamlit run webapp/streamlit_app.py
"""
import importlib.util
import json
import re
import sys
import tempfile
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import torch  # noqa: F401  (load PyTorch before TensorFlow; the other order can crash)
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IST = ZoneInfo("Asia/Kolkata")          # the server runs on UTC, the task windows are Indian time
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CARNIVORES = {"bear", "cheetah", "lion", "tigers"}
MAX_VIDEO_FRAMES = 60


def load_module(name, relative):
    """The task folders reuse file names (pipeline.py), so load each under its own name."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# Only one task's models are kept in memory at a time (free hosting has little RAM).
@st.cache_resource(max_entries=1, show_spinner="Loading models, this can take a minute...")
def load(task):
    if task == "emotion":
        t4 = load_module("t4", "TASK4/pipeline.py")
        return t4, t4.load_emotion_model(), cv2.CascadeClassifier(str(t4.FACE_CASCADE))
    if task == "attendance":
        t1 = load_module("t1", "TASK1/attendance_system.py")
        recogniser = cv2.face.LBPHFaceRecognizer_create()
        recogniser.read(t1.RECOGNIZER_PATH)
        labels = json.loads(Path(t1.LABELS_PATH).read_text())
        return (t1, t1.load_emotion_model(), recogniser, {int(k): v for k, v in labels.items()},
                cv2.CascadeClassifier(t1.CASCADE_PATH))
    if task == "animals":
        from ultralytics import YOLO
        return YOLO(str(ROOT / "TASK2" / "animal_best.pt"))
    if task == "drowsy":
        t3 = load_module("t3", "TASK3/pipeline.py")
        return t3, t3.Analyzer()
    if task == "nationality":
        t4 = load_module("t4", "TASK4/pipeline.py")
        return t4, t4.Analyzer()
    if task == "sign":
        import joblib
        sys.path.insert(0, str(ROOT / "TASK5"))
        common = load_module("common", "TASK5/common.py")
        return common, common.HandTracker(), joblib.load(common.MODEL_FILE)
    t6 = load_module("t6", "TASK6/pipeline.py")
    return t6, t6.Analyzer()


# ---------------- input helpers ----------------
def to_bgr(file):
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img.thumbnail((1600, 1600))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def show(frame, slot=st):
    slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)


def photo(key, camera=False):
    """Upload (or camera snapshot). Returns a BGR image or None."""
    source = st.radio("Input", ["Upload", "Camera"], horizontal=True, key=key + "src") if camera else "Upload"
    if source == "Camera":
        file = st.camera_input("Take a photo", key=key + "cam")
    else:
        file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"], key=key)
    return None if file is None else to_bgr(file)


def video_frames(key):
    """Upload a video; yields up to MAX_VIDEO_FRAMES frames spread over it."""
    file = st.file_uploader("Upload a short video", type=["mp4", "avi", "mov", "mkv"], key=key)
    if file is None or not st.button("Process video", key=key + "go"):
        return
    with tempfile.NamedTemporaryFile(suffix=Path(file.name).suffix) as tmp:
        tmp.write(file.getvalue())
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or MAX_VIDEO_FRAMES
        step = max(1, -(-total // MAX_VIDEO_FRAMES))
        i = done = 0
        while done < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                done += 1
                yield frame
            i += 1
        cap.release()


def in_window(start, end):
    if st.session_state.get("demo"):
        st.info(f"Demo mode: the {start:%I:%M %p} - {end:%I:%M %p} limit is switched off.")
        return True
    now = datetime.now(IST).time()
    if start <= now < end:
        return True
    st.warning(f"This task works only from {start:%I:%M %p} to {end:%I:%M %p} IST. "
               f"It is now {now:%I:%M %p} IST.")
    return False


# ---------------- pages ----------------
def page_emotion():
    frame = photo("emo", camera=True)
    if frame is None:
        return
    t4, model, cascade = load("emotion")
    faces = cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.2, 6, minSize=(40, 40))
    out, found = frame.copy(), []
    for x, y, w, h in faces:
        gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(gray, (48, 48)).astype("float32")[None, :, :, None]
        found.append(EMOTIONS[int(np.argmax(model(roi, training=False)))])
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 3)
    show(out)
    st.success("Emotion: " + ", ".join(found)) if found else st.info("No face found.")


def largest_face(cascade, gray):
    faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
    return max(faces, key=lambda f: f[2] * f[3]) if len(faces) else None


def session_people(labels):
    """{id: name} for this visit: registered students and added people, minus removed ones."""
    removed = st.session_state.get("removed", set())
    people = {k: v for k, v in labels.items() if k not in removed}
    first_new = max(labels, default=-1) + 1
    for i, name in enumerate(st.session_state.get("students", {})):
        people[first_new + i] = name
    return people


def session_recogniser(t1, recogniser, labels):
    """Adds this visitor's photos to a private copy. The shared model is never changed."""
    added = st.session_state.get("students", {})
    if not added:
        return recogniser
    own = cv2.face.LBPHFaceRecognizer_create()
    own.read(t1.RECOGNIZER_PATH)
    faces, ids = [], []
    for new_id, samples in enumerate(added.values(), start=max(labels, default=-1) + 1):
        for face in samples:
            # mirrored, darker and brighter copies help when there are only a few photos
            for copy in (face, cv2.flip(face, 1), cv2.convertScaleAbs(face, alpha=0.8),
                         cv2.convertScaleAbs(face, alpha=1.2)):
                faces.append(copy)
                ids.append(new_id)
    own.update(faces, np.array(ids))
    return own


def identify(recogniser, face, people, threshold):
    """Closest person who has not been removed, or None if nobody is close enough."""
    collector = cv2.face.StandardCollector_create()
    recogniser.predict_collect(face, collector)
    for label, distance in collector.getResults(sorted=True):
        if label in people:
            return people[label] if distance < threshold else None
    return None


def register_student():
    added = st.session_state.setdefault("students", {})
    st.caption("Type a name, take a clear front-facing photo and press Save. Two or three photos "
               "work better than one. Your photos are not saved to the project and are "
               "forgotten when you close or reload the page.")
    name = " ".join(re.sub(r"[^\w ]", " ", st.text_input("Name", max_chars=30)).split())
    frame = photo("reg", camera=True)
    if frame is not None and st.button("Save this photo"):
        _, _, _, labels, cascade = load("attendance")
        labels = session_people(labels)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = largest_face(cascade, gray)
        if not name:
            st.error("Type a name first.")
        elif name.lower() in (n.lower() for n in labels.values()):
            st.error("That name is already registered. Use a different one.")
        elif face is None:
            st.error("No face found. Try again, facing the camera in good light.")
        else:
            x, y, w, h = face
            added.setdefault(name, []).append(cv2.resize(gray[y:y + h, x:x + w], (200, 200)))
            st.success(f"Saved. {name} now has {len(added[name])} photo(s). "
                       "Switch to Take attendance above.")
    remove_person()


def remove_person():
    added = st.session_state.setdefault("students", {})
    removed = st.session_state.setdefault("removed", set())
    labels = load("attendance")[3]
    people = session_people(labels)
    st.subheader("Remove a person")
    st.caption("This affects only your visit. Reloading the page brings registered students back.")
    if not people:
        st.write("Nobody is registered.")
        return
    name = st.selectbox("Person", list(people.values()))
    if st.button("Remove"):
        if name in added:
            del added[name]
        else:
            removed.update(k for k, v in labels.items() if v == name)
        st.session_state.get("attendance", {}).pop(name, None)
        st.rerun()


def page_attendance():
    action = st.radio("Action", ["Take attendance", "Add yourself"], horizontal=True)
    if action == "Add yourself":
        register_student()
        return
    if not in_window(time(9, 30), time(10, 0)):
        return
    st.caption("Recognises registered students. To try it yourself, choose Add yourself first.")
    marked = st.session_state.setdefault("attendance", {})
    frame = photo("att", camera=True)
    t1, model, recogniser, labels, cascade = load("attendance")
    recogniser = session_recogniser(t1, recogniser, labels)
    labels = session_people(labels)
    if frame is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out = frame.copy()
        for x, y, w, h in cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60)):
            face = gray[y:y + h, x:x + w]
            name = identify(recogniser, cv2.resize(face, (200, 200)), labels, t1.MATCH_THRESHOLD)
            roi = cv2.resize(face, (48, 48))[None, :, :, None].astype("float32")
            emotion = EMOTIONS[int(np.argmax(model(roi, training=False)))]
            if name and name not in marked:
                marked[name] = (emotion, datetime.now(IST).strftime("%H:%M:%S"))
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0) if name else (0, 0, 255), 3)
            cv2.putText(out, f"{name or 'Unknown'} {emotion}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if name else (0, 0, 255), 2)
        show(out)
    today = datetime.now(IST).strftime("%Y-%m-%d")
    rows = [{"Name": n, "Date": today, "Status": "Present" if n in marked else "Absent",
             "Emotion": marked.get(n, ("", ""))[0], "Time": marked.get(n, ("", ""))[1]}
            for n in labels.values()]
    if not rows:
        st.info("Nobody is registered. Choose Add yourself first.")
        return
    st.table(rows)
    header = ",".join(rows[0]) + "\n"
    csv = header + "".join(",".join(r.values()) + "\n" for r in rows)
    st.download_button("Download CSV", csv, f"attendance_{today}.csv", "text/csv")


def animals_on(model, frame, thorough=False):
    out, carnivores, names = frame.copy(), 0, []
    if thorough:    # single images: two passes (too slow for video)
        found = load_module("animal_detect", "TASK2/detect.py").detect(model, frame)
    else:
        found = [(model.names[int(b.cls[0])], float(b.conf[0]), tuple(map(int, b.xyxy[0])))
                 for b in model(frame, conf=0.25, verbose=False)[0].boxes]
    for name, _, (x1, y1, x2, y2) in found:
        meat = name.lower() in CARNIVORES
        color = (0, 0, 255) if meat else (0, 200, 0)
        carnivores += meat
        names.append(name)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.putText(out, name, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out, carnivores, names


def popup(text):
    st.toast(text, icon="⚠️")
    st.error(text)


def page_animals():
    if st.radio("Type", ["Image", "Video"], horizontal=True) == "Image":
        frame = photo("ani")
        if frame is None:
            return
        out, meat, names = animals_on(load("animals"), frame, thorough=True)
        show(out)
        st.write("Animals:", ", ".join(names) or "none")
        popup(f"Carnivorous animals detected: {meat}")
    else:
        slot, most, seen = st.empty(), 0, set()
        for frame in video_frames("aniv"):
            out, meat, names = animals_on(load("animals"), frame)
            most, _ = max(most, meat), seen.update(names)
            show(out, slot)
        if seen:
            st.write("Animals:", ", ".join(sorted(seen)))
            popup(f"Most carnivores in one frame: {most}")


def page_drowsy():
    if st.radio("Type", ["Image", "Video"], horizontal=True) == "Image":
        frame = photo("dro")
        if frame is None:
            return
        t3, analyzer = load("drowsy")
        result = analyzer.process(frame)
        show(t3.draw(frame, result))
        st.text(t3.image_summary(result))
        if result.sleeping_count:
            popup(f"Sleeping: {result.sleeping_count}. Ages: {t3.ages_text(result.sleeping_ages)}")
    else:
        slot, summary = st.empty(), None
        for frame in video_frames("drov"):
            t3, analyzer = load("drowsy")
            if summary is None:
                analyzer.reset_tracking()
                summary = t3.VideoSummary()
            result = analyzer.process(frame, track=True)
            summary.update(result)
            show(t3.draw(frame, result), slot)
        if summary:
            popup(summary.text())


def page_nationality():
    st.caption("A face does not show nationality. These are rough guesses from appearance.")
    frame = photo("nat")
    if frame is None:
        return
    t4, analyzer = load("nationality")
    people = analyzer.process(frame)
    show(t4.draw(frame, people))
    st.text(t4.report(people))


def page_sign():
    if not in_window(time(18, 0), time(22, 0)):
        return
    st.caption("Signs: Hello, I love you, Yes, No, Good, Peace. "
               "Live video is in the desktop app; here, take a snapshot.")
    frame = photo("sig", camera=True)
    if frame is None:
        return
    common, tracker, model = load("sign")
    hand = tracker.find(frame)
    if hand is None:
        show(frame)
        st.info("No hand found.")
        return
    probs = model.predict_proba(common.features(*hand)[None])[0]
    k = int(np.argmax(probs))
    common.draw_hand(frame, hand[0])
    show(frame)
    st.success(f"{model.classes_[k] if probs[k] >= 0.6 else 'Unknown sign'} ({probs[k]:.0%})")


def page_cars():
    frame = photo("car")
    if frame is None:
        return
    t6, analyzer = load("cars")
    cars, people = analyzer.process(frame)
    show(t6.draw(frame, cars, people))
    st.text(t6.summary(cars, people))
    st.caption("Red box: blue car. Blue box: other car. Green box: person.")


PAGES = {
    "Emotion detector": page_emotion,
    "1. Attendance": page_attendance,
    "2. Animal detection": page_animals,
    "3. Drowsiness detection": page_drowsy,
    "4. Nationality detection": page_nationality,
    "5. Sign language": page_sign,
    "6. Car colour detection": page_cars,
}

st.set_page_config(page_title="Internship Project", layout="centered")
choice = st.sidebar.radio("Choose a task", list(PAGES))
st.sidebar.toggle("Demo mode (ignore time limits)", key="demo",
                  help="For testing only. Applies to Attendance and Sign language.")
st.title(choice)
PAGES[choice]()
