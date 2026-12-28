# Task 2: Animal Detection

YOLOv8n trained on a Roboflow wild-animal dataset (bear, cheetah, cow, elephant, lion, sheep, tigers). Carnivores are boxed in red, with a pop-up count. Works on images and video.

| Model   | mAP50 | mAP50-95 | Precision | Recall |
| ------- | ----- | -------- | --------- | ------ |
| YOLOv8n | 0.928 | 0.677    | 0.893     | 0.900  |

Run `python animal_detector_gui.py`. Training notebook: `animal_training_kaggle.ipynb`.

Dataset :https://app.roboflow.com/trial-bescy/animals-ytmnj

Only the seven listed animals can be detected.
