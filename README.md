# Emotion Detection Internship Project

An emotion detector (training project) extended with six computer-vision tasks, all opened from one menu.

**Live demo:** https://emotional-detector-internship-vhvctwsbxzkgfz6jpz3jmx.streamlit.app/ (turn on Demo mode in the sidebar to try Attendance and Sign Language at any time)

## Contents
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [The tasks](#the-tasks)
- [Results](#results)
- [Training](#training)
- [Troubleshooting](#troubleshooting)
- [Limitations and ethics](#limitations-and-ethics)

## Quick start

Needs Python 3.12 or newer, and a webcam for Tasks 1 and 5.

```
git clone https://github.com/karthiknitc/emotional-detector-internship.git
cd emotional-detector-internship
python -m venv venv
venv\Scripts\activate          (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```

Press **Open** next to a task. Models can take a while to load the first time.

## Web app

`webapp/streamlit_app.py` offers the tasks in a browser. Run it locally with `streamlit run webapp/streamlit_app.py` (after `pip install streamlit`).

It differs from the desktop apps: the camera takes snapshots instead of live video, video processing uses at most 60 frames, and on the attendance page **Add yourself** registers a face, and **Remove** takes a person out, for your own visit only (nothing is saved). Time windows use Indian time (IST).

**Demo mode** ignores the time limits of Tasks 1 and 5 for testing and review. It is off by default: a sidebar switch in the web app, a checkbox in Sign Language, and menu option 5 in Attendance.

## Project structure

```
main.py                   main menu
webapp/                   web version (Streamlit)
packages.txt              system libraries for the web host
gui.py                    training project: emotion detector
model_creation.ipynb      emotion model training notebook
model_weights1.h5         emotion model weights
requirements.txt          one environment for every task
TASK1/                    attendance system
TASK2/                    animal detection
TASK3/                    drowsiness detection
TASK4/                    nationality detection
TASK5/                    sign language detection
TASK6/                    car colour detection
```

## The tasks

### Training project: emotion detector
Upload a face photo to get one of seven emotions: angry, disgust, fear, happy, neutral, sad, surprise.

### Task 1: Attendance system
Console menu: **1** register a student, **2** train the recogniser, **3** take attendance (`q` saves). Works only from **9:30 to 10:00 AM**. Recognised students are marked present with emotion and time, others absent, in `attendance_YYYY-MM-DD.csv`. [More](TASK1/README.md)

### Task 2: Animal detection
Detects bear, cheetah, cow, elephant, lion, sheep and tigers in images and video. Carnivores are boxed in red, with a pop-up count. [More](TASK2/README.md)

### Task 3: Drowsiness detection
Counts people in an image or video, marks sleepers in red, estimates their age and shows a pop-up. [More](TASK3/README.md)

### Task 4: Nationality detection
Upload a photo to get an estimated nationality and emotion, plus:

| Group | Also shown |
|---|---|
| Indian | age, dress colour |
| United States | age |
| African | dress colour |
| Other | nothing more |

[More](TASK4/README.md)

### Task 5: Sign language detection
Recognises Hello, I love you, Yes, No, Good and Peace from an image or live camera, only from **6 to 10 PM**. Hand shapes and how to record your own samples: [More](TASK5/README.md)

### Task 6: Car colour detection
Counts cars in a traffic photo and names their colours. Blue cars get a red box, other cars a blue box, people a green box. [More](TASK6/README.md)

## Results

| Task | Model | Score | Measured on |
|---|---|---|---|
| 1 Attendance | LBPH + emotion CNN | not measured | |
| 2 Animals | YOLOv8n | mAP50 0.928, precision 0.893, recall 0.900 | dataset validation data |
| 3 Drowsiness | YOLOv8n | mAP50 0.984, precision 0.966, recall 0.978 | dataset validation data |
| 3 Age | MobileNetV2 | mean absolute error 5.9 years | UTKFace test images |
| 4 Nationality | MobileNetV2 | accuracy 80.9% | 2,372 UTKFace images |
| 5 Sign language | MediaPipe + Random Forest | accuracy 99.6% | 240 held-out samples, one signer |
| 6 Car colour | MobileNetV2 | accuracy 82.9%, 15 colours | 1,556 VCoR test images |

Everyday accuracy can be lower than these figures. Charts are in each task's `results/` folder.

## Training

| Model | Notebook or script | Data |
|---|---|---|
| Emotion | `model_creation.ipynb` | 7-class face images (28,709 train, 7,178 test) |
| Attendance recogniser | `TASK1/attendance_system.py` | webcam samples |
| Animal detector | `TASK2/animal_training_kaggle.ipynb` | [Roboflow animals](https://app.roboflow.com/trial-bescy/animals-ytmnj) |
| Sleep detector | `TASK3/notebooks/detector_train.ipynb` | [Roboflow sleep detection](https://universe.roboflow.com/trial-bescy/sleep-detection-dhiyn-kmqkh/dataset/1) |
| Age | `TASK3/notebooks/age_model_utkface.ipynb` | UTKFace |
| Nationality | `TASK4/notebooks/nationality_model_utkface.ipynb` | UTKFace (Aligned & Cropped) |
| Sign language | `TASK5/collect.py`, `TASK5/train.py` | own webcam samples |
| Car colour | `TASK6/notebooks/car_colour_vcor.ipynb` | VCoR |

Cars and people are found with YOLOv8n pre-trained on COCO; hands with Google's MediaPipe. Datasets are not stored in this repository. The notebook `model_creation.ipynb` shows a smaller network than the saved weights.

## Troubleshooting

| Problem | What to do |
|---|---|
| A task says it is closed | Tasks 1 and 5 work only in their time windows (computer's local time) |
| `cv2` has no `CascadeClassifier` or `face` | Use a fresh virtual environment and `requirements.txt` |
| Webcam does not open | Close other apps that are using the camera |
| Task 1 does not recognise anyone | Register a student and train first |

## Limitations and ethics

- A face does not show nationality. Task 4 gives rough guesses from appearance, based on race labels. Do not use them for decisions about people.
- Get consent before registering or analysing someone's face.
- Attendance recognition is basic and can mistake a stranger for a registered student.
- Age estimates can be far off.
- Light cars can be labelled beige or gold.
- Sign recognition covers still poses and was trained on one person.
- Only cars are counted in Task 6, not buses, trucks or two-wheelers.
