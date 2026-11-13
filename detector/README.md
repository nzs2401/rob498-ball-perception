# Ball Detection Evaluation

Evaluates a COCO-pretrained YOLOv8n sports-ball detector on the TORSO-21 real-world test dataset.

## Setup

Install dependencies:

```bash
pip install ultralytics opencv-python matplotlib pandas pyyaml
```

Download the dataset:

```bash
cd ~
git clone https://github.com/bit-bots/TORSO_21_dataset.git
cd TORSO_21_dataset
python scripts/download_dataset.py --real --test
```

## Run Evaluation

From the detector directory:

```bash
python evaluate_detector.py
```

For a quick test:

```bash
python evaluate_detector.py --limit 50
```

## Evaluation Method

- Detector: COCO-pretrained YOLOv8n
- Dataset: TORSO-21 real-world test split
- Confidence threshold: 0.25
- IoU matching threshold: 0.50
- Inference resolution: 640
- Ball diameter: geometric mean of bounding-box width and height
- One-to-one ground-truth matching using highest IoU first

## Checkpoint Results

- Ball-positive images: 827
- Ground-truth balls: 911
- Matched detections: 566
- Missed detections: 345
- Overall miss rate: 37.87%
- Mean matched center error: 1.67 pixels

| Ball diameter (px) | Samples | Miss rate |
|---|---:|---:|
| 10–20 | 41 | 75.61% |
| 20–40 | 231 | 34.20% |
| 40–80 | 313 | 33.55% |
| 80+ | 326 | 39.88% |

![Miss rate versus ball size](results/miss_rate_vs_ball_size.png)

## Output Files

- `results/ball_detection_results.csv`: Per-ball detection outcomes and signed center/radius errors.
- `results/miss_rate_by_size.csv`: Aggregated miss rates and pixel errors by diameter.
- `results/miss_rate_vs_ball_size.png`: Checkpoint figure.

## Limitations

This is a preliminary general-purpose detector baseline, not an evaluation of the native Bit-Bots detector. Pixel errors are calculated only for successfully matched detections. The experiment evaluates recall and localization error, not false-positive rates.
