# Task 6: Car Colour Detection

Upload a traffic-signal image to count the cars, see their colours and count any people.

- **Red** box: blue car
- **Blue** box: car of any other colour
- **Green** box: person

## Models
| Part | Model | Training |
|---|---|---|
| Find cars and people | YOLOv8n | pre-trained on COCO |
| Car colour | MobileNetV2 classifier | trained by us on VCoR (Kaggle) |

## Setup
1. Run `notebooks/car_colour_vcor.ipynb` on Kaggle with the VCoR dataset and GPU.
2. Put `colour_model.keras` and `colour_classes.json` in `weights/`, charts and metrics in `results/`.
3. `pip install -r requirements.txt` then `python gui.py`

Command line: `python pipeline.py --source traffic.jpg`

## Results

Colour classifier test accuracy **82.9%** across 15 colours. For blue cars: precision 0.96, recall 0.95. Car detection itself was not scored. See `results/`.

## Limitations
- Only COCO "car" is counted, not buses, trucks or two-wheelers.
- Drivers and riders visible in the image are counted as people.
- Night scenes, glare and tiny or hidden cars reduce accuracy.
