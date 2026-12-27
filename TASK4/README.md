# Task 4: Nationality Detection

Upload a photo to see each person's estimated nationality and emotion, plus extra details that depend on the nationality. Built on the emotion-detection training project.

| Nationality | Nationality | Emotion | Age | Dress colour |
|---|---|---|---|---|
| Indian | yes | yes | yes | yes |
| United States | yes | yes | yes | no |
| African | yes | yes | no | yes |
| Other | yes | yes | no | no |

## Models

| Part | Model | Source |
|---|---|---|
| Face finding | Haar cascade | training project |
| Emotion | CNN, 7 classes | training project (`model_weights1.h5`) |
| Nationality | MobileNetV2 classifier | new, trained on UTKFace |
| Age | MobileNetV2 regressor | Task 3, trained on UTKFace |
| Dress colour | k-means on the area below the face | no training |

## Setup

1. Train: run `notebooks/nationality_model_utkface.ipynb` on Kaggle with a UTKFace dataset and GPU.
2. Put `nationality_model.keras` in `weights/`, and the charts and metrics in `results/`.
3. Run:

```
pip install -r requirements.txt
python gui.py
```

Command line: `python pipeline.py --source photo.jpg`

Keep the `TASK3` folder and the repository's root files in place; this task uses them.

## Results

Test accuracy **80.9%** on 2,372 UTKFace images.

| Class | Precision | Recall |
|---|---|---|
| Indian | 0.76 | 0.72 |
| United States | 0.86 | 0.86 |
| African | 0.79 | 0.89 |
| Other | 0.77 | 0.71 |

Accuracy on everyday photos is lower and has not been measured. Charts are in `results/`.

## Limitations

- **A face does not show nationality.** UTKFace has race labels only. The model maps Indian to "Indian", Black to "African", White to "United States" and Asian/Others to "Other". People of any appearance can be American or any other nationality, so results are rough estimates, not facts about a person, and should not be used for any real decision.
- Dress colour can be wrong if the chest is hidden, patterned or strongly lit.
- Faces should be clear and front-facing.
