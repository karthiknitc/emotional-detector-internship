# Task 3: Drowsiness Detection (asleep vs awake in a vehicle)

Detects every person in an image or video, marks who is **awake** (green box) and who is **sleeping** (red box), predicts the **approximate age** of each sleeping person, and shows a pop-up with the counts and ages.

This builds on my training project (YOLOv8 detection on a Roboflow dataset, trained on Kaggle) with one extra model for age.

## How it works

| Stage | Model | Training |
|---|---|---|
| 1. Find people, classify `awake` / `sleeping` | YOLOv8n detector | Roboflow dataset, trained on Kaggle |
| 2. Age of each sleeping person | MobileNetV2 regressor on the cropped face (20% padding) | UTKFace, trained on Kaggle |

The detector runs once per frame, so the total people count and the sleeping count come from the same pass. The age model only runs on boxes labelled sleeping. In video, people are tracked (by head position) and each person's age is the median of their last 15 predictions, which reduces jitter.

People whose face is not found (often because their eyes are closed) are picked up by a second, pre-trained YOLOv8n person detector (`weights/person_detector.pt`).

## Outputs

- Awake: green box, label `awake`
- Sleeping: red box, label `sleeping | ~34` (age is approximate)
- Pop-up: total people, awake, sleeping, and the ages of the sleeping people
- Video: the pop-up appears when the video ends or when **Stop** is pressed. It reports the frame with the most sleeping people and their ages.
- Annotated images/videos are saved in `results/` (can be turned off in the GUI)

## Folder layout

```
TASK3/
  gui.py                 Tkinter GUI (image + video, preview, pop-up)
  pipeline.py            detector + age model + drawing, also usable from the command line
  requirements.txt
  weights/
    detector.pt          YOLOv8 weights (from Kaggle)
    age_model.keras      age model (from Kaggle)
  notebooks/
    age_model_utkface.ipynb
    detector_train.ipynb
  results/               sample outputs
```

## Run

```
pip install -r requirements.txt
python gui.py
```

Command line, no GUI:

```
python pipeline.py --source test.jpg
python pipeline.py --source drive.mp4
```

Use the same TensorFlow major version locally as in the Kaggle notebook when loading `age_model.keras`.

## Training

**Age model**: `notebooks/age_model_utkface.ipynb`. On Kaggle, add a UTKFace dataset as input and turn on the GPU. MobileNetV2 is trained on 128x128 face crops: the head first, then the whole network, with rotation, zoom and brightness augmentation for tilted faces. Samples are weighted so rare ages count more. The test MAE is printed at the end of the notebook. The exported model contains its own preprocessing and returns the age in years.

**Detector**: `notebooks/detector_train.ipynb`, same setup as Task 2 (Roboflow dataset, 640 resize, YOLOv8n).

## Results

| Model | Metric | Score |
|---|---|---|
| Awake / sleeping detector (YOLOv8n) | mAP50 / precision / recall | 0.984 / 0.966 / 0.978 |
| Same detector on group collages | mAP50 | 0.976 |
| Age model | test mean absolute error | 5.9 years |

Dataset: [Roboflow sleep-detection](https://universe.roboflow.com/trial-bescy/sleep-detection-dhiyn-kmqkh/dataset/1) and UTKFace. Charts are in `results/`.

## Limitations

- Age from a blurry or tilted sleeping face is approximate (UTKFace-style error of several years).
- The detector's `sleeping` class depends on how the dataset labels it. Class names containing "sleep" or "drows" count as sleeping (`SLEEP_KEYWORDS` in `pipeline.py`).
