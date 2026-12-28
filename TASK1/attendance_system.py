import os
import json
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, time
from keras.layers import Input, Conv2D, BatchNormalization, Activation, MaxPooling2D, Dropout, Flatten, Dense
from keras.models import Model

# ================= PATHS =================
# Folder layout:
#   Emotion_detection/            <- ROOT_DIR  (shared emotion model + cascade)
#       model_a1.json, model_weights1.h5, haarcascade_frontalface_default.xml
#       TASK1/                    <- BASE_DIR  (this script, students, outputs)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)


def find_shared_file(filename):
    """Look next to this script first, then in the parent (Emotion_detection) folder."""
    for folder in (BASE_DIR, ROOT_DIR):
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not find '{filename}' in {BASE_DIR} or {ROOT_DIR}. "
        "Place it in one of those folders."
    )


# Files that live in TASK1 (created/used by this script)
STUDENTS_DIR = os.path.join(BASE_DIR, "students")
RECOGNIZER_PATH = os.path.join(BASE_DIR, "student_recognizer.yml")
LABELS_PATH = os.path.join(BASE_DIR, "student_labels.json")

# Shared files from the Emotion_detection folder
MODEL_WEIGHTS = find_shared_file("model_weights1.h5")
CASCADE_PATH = find_shared_file("haarcascade_frontalface_default.xml")

# ================= CONFIGURATION =================

EMOTIONS_LIST = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Allowed attendance window: 9:30 AM to 10:00 AM
START_TIME = time(9, 30)
END_TIME = time(10, 0)

# Set to True ONLY while testing outside 9:30 AM - 10:00 AM.
# Keep False for final submission/demo!
BYPASS_TIME_CHECK = False

# Lower confidence = stricter match in LBPH (typically 60-85 works well)
MATCH_THRESHOLD = 80
# =================================================

os.makedirs(STUDENTS_DIR, exist_ok=True)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def load_emotion_model():
    inputs = Input(shape=(48, 48, 1), name="input_1")

    def conv_block(x, filters, kernel_size, drop_rate=0.25):
        x = Conv2D(filters=filters, kernel_size=kernel_size, padding="same")(x)
        x = BatchNormalization()(x)
        x = Activation("relu")(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Dropout(drop_rate)(x)
        return x

    x = conv_block(inputs, 64, (3, 3))
    x = conv_block(x, 128, (5, 5))
    x = conv_block(x, 512, (3, 3))
    x = conv_block(x, 512, (3, 3))

    x = Flatten()(x)

    x = Dense(256)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.25)(x)

    x = Dense(512)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.25)(x)

    outputs = Dense(7, activation="softmax")(x)
    model = Model(inputs=inputs, outputs=outputs, name="model")
    model.load_weights(MODEL_WEIGHTS)
    return model


def is_within_attendance_window():
    if BYPASS_TIME_CHECK:
        return True
    now = datetime.now().time()
    return START_TIME <= now <= END_TIME


def register_student():
    name = input("Enter student name (no spaces, e.g. Rahul_Sharma): ").strip()
    if not name:
        print("Invalid name.")
        return

    student_folder = os.path.join(STUDENTS_DIR, name)
    os.makedirs(student_folder, exist_ok=True)

    mode = input("Register via [1] Webcam capture (recommended) or [2] Photo file path? ").strip()

    if mode == "2":
        img_path = input("Enter full path to student photo: ").strip().strip('"')
        img = cv2.imread(img_path)
        if img is None:
            print("Could not read image.")
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            print("No face detected in that photo. Try a clearer front-facing photo.")
            return
        x, y, w, h = faces[0]
        face_crop = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        cv2.imwrite(os.path.join(student_folder, "1.jpg"), face_crop)
        print(f"Saved photo for {name}.")
    else:
        cap = cv2.VideoCapture(0)
        count = 0
        target = 20
        print(f"Look at the camera. Capturing {target} samples for {name}... Press 'q' to cancel.")

        while count < target:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                count += 1
                face_crop = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                cv2.imwrite(os.path.join(student_folder, f"{count}.jpg"), face_crop)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Captured {count}/{target}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if count >= target:
                    break

            cv2.imshow("Register Student", frame)
            if cv2.waitKey(100) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        print(f"Captured {count} samples for {name}.")


def train_student_model():
    faces = []
    labels = []
    label_map = {}
    current_id = 0

    for student_name in sorted(os.listdir(STUDENTS_DIR)):
        student_folder = os.path.join(STUDENTS_DIR, student_name)
        if not os.path.isdir(student_folder):
            continue

        label_map[current_id] = student_name
        for img_file in os.listdir(student_folder):
            img_path = os.path.join(student_folder, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(current_id)
        current_id += 1

    if len(faces) == 0:
        print("No student face samples found. Register at least one student first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(RECOGNIZER_PATH)

    with open(LABELS_PATH, "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"Trained student recognition model on {len(label_map)} student(s) ({len(faces)} samples).")


def run_attendance():
    if not is_within_attendance_window():
        print(f"Attendance is only allowed between {START_TIME.strftime('%I:%M %p')} and {END_TIME.strftime('%I:%M %p')}.")
        return

    if not os.path.exists(RECOGNIZER_PATH) or not os.path.exists(LABELS_PATH):
        print("Student model not found. Run option 2 (Train Model) first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(RECOGNIZER_PATH)

    with open(LABELS_PATH, "r") as f:
        label_map = {int(k): v for k, v in json.load(f).items()}

    emotion_model = load_emotion_model()

    # Track present students: {name: {"Emotion": ..., "Time": ...}}
    present_records = {}

    cap = cv2.VideoCapture(0)
    print("Live attendance started. Press 'q' to stop and save attendance CSV.")

    while True:
        if not is_within_attendance_window():
            print("Attendance window closed. Stopping session.")
            break

        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_gray = gray[y:y+h, x:x+w]

            # 1. Identify Student
            face_for_id = cv2.resize(face_gray, (200, 200))
            label_id, confidence = recognizer.predict(face_for_id)

            if confidence < MATCH_THRESHOLD and label_id in label_map:
                student_name = label_map[label_id]
                color = (0, 255, 0)
            else:
                student_name = "Unknown"
                color = (0, 0, 255)

            # 2. Detect Emotion (same preprocessing as gui.py)
            roi = cv2.resize(face_gray, (48, 48))
            pred = emotion_model.predict(roi[np.newaxis, :, :, np.newaxis], verbose=0)
            emotion = EMOTIONS_LIST[int(np.argmax(pred))]

            # 3. Record Present + Timestamp (first time detected)
            if student_name != "Unknown" and student_name not in present_records:
                present_records[student_name] = {
                    "Emotion": emotion,
                    "Time": datetime.now().strftime("%H:%M:%S")
                }

            # Draw overlay
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{student_name} | {emotion}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Attendance & Emotion System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Build final attendance sheet (Present + Absent)
    rows = []
    for student_name in label_map.values():
        if student_name in present_records:
            rows.append({
                "Student Name": student_name,
                "Status": "Present",
                "Emotion": present_records[student_name]["Emotion"],
                "Time of Identification": present_records[student_name]["Time"]
            })
        else:
            rows.append({
                "Student Name": student_name,
                "Status": "Absent",
                "Emotion": "N/A",
                "Time of Identification": "N/A"
            })

    df = pd.DataFrame(rows)
    output_file = os.path.join(BASE_DIR, f"attendance_{datetime.now().strftime('%Y-%m-%d')}.csv")
    df.to_csv(output_file, index=False)
    print(f"\nAttendance saved to {output_file}")
    print(df.to_string(index=False))


def main():
    global BYPASS_TIME_CHECK
    while True:
        print("\n=== Attendance System Model ===")
        print("1. Register a Student")
        print("2. Train Student Recognition Model")
        print("3. Start Live Attendance")
        print("4. Exit")
        print(f"5. Demo mode, ignores the time limit: {'ON' if BYPASS_TIME_CHECK else 'OFF'}")
        choice = input("Choose an option (1-5): ").strip()

        if choice == "1":
            register_student()
        elif choice == "2":
            train_student_model()
        elif choice == "3":
            run_attendance()
        elif choice == "4":
            break
        elif choice == "5":
            BYPASS_TIME_CHECK = not BYPASS_TIME_CHECK
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()