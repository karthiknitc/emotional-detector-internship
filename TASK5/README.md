# Task 5: Sign Language Detection

Recognises a few signs from an uploaded image or the live webcam, **only between 6 PM and 10 PM** (computer's local time).

## How it works

MediaPipe (pre-trained, by Google) finds 21 points on the hand. Our own Random Forest classifier, trained on samples we record, turns those points into a word.

## Words

| Word       | Hand shape                                  |
| ---------- | ------------------------------------------- |
| Hello      | open palm, fingers up                       |
| I love you | thumb, index and little finger out          |
| Yes        | closed fist                                 |
| No         | index and middle fingers touching the thumb |
| Good       | thumbs up                                   |
| Peace      | index and middle fingers in a V             |

These are still hand poses. Signs that need movement (as some do in real sign languages) are simplified to one pose.

## Run

Use the single environment from the repository root (`pip install -r requirements.txt` there), then run these from `TASK5`.

```
python collect.py              (press 1-6 to pick a word, SPACE to record)
python train.py
python gui.py                  (6 PM - 10 PM)
```

The first run downloads MediaPipe's hand model, so it needs internet.

## Results

Test accuracy **99.6%** on 240 held-out samples (6 signs, one signer). Accuracy for other people is likely lower. See `results/metrics.txt` and `results/confusion_matrix.png`.

## Limitations

- Trained on one person's hands, so it may be weaker for others.
- One hand at a time, no sentences or moving signs.

For testing only, tick **Demo mode** to ignore the time limit. It is off by default.
