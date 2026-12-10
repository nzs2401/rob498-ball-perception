
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from ultralytics import YOLO


# Configuration
DATASET = Path.home() / "TORSO_21_dataset/data/reality/test"
OUTPUT = Path(__file__).resolve().parent / "results"

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50
BALL_CLASS = 32

SIZE_BINS = [0, 10, 20, 40, 80, np.inf]
SIZE_LABELS = ["0-10", "10-20", "20-40", "40-80", "80+"]


def compute_iou(a, b):
    """Intersection over union between two bounding boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def box_geometry(box):
    """Return center and equivalent-area diameter."""
    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    diameter = np.sqrt(width * height)

    return cx, cy, diameter


def get_ball_annotations(info):
    """Extract valid, visible ground-truth ball boxes."""
    balls = []

    for ann in info.get("annotations", []):
        if ann.get("type") != "ball":
            continue

        if not ann.get("in_image", False):
            continue

        points = np.asarray(ann["vector"], dtype=float)

        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)

        if x2 <= x1 or y2 <= y1:
            continue

        balls.append({
            "box": [x1, y1, x2, y2],
            "blurred": ann.get("blurred", False),
            "concealed": ann.get("concealed", False),
        })

    return balls


def match_boxes(ground_truth, predictions):
    """One-to-one matching using highest IoU first."""
    candidates = []

    for i, gt in enumerate(ground_truth):
        for j, pred in enumerate(predictions):
            iou = compute_iou(gt["box"], pred)

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, i, j))

    candidates.sort(reverse=True)

    matched_gt = {}
    used_predictions = set()

    for iou, i, j in candidates:
        if i in matched_gt or j in used_predictions:
            continue

        matched_gt[i] = (j, iou)
        used_predictions.add(j)

    return matched_gt


def evaluate(limit=None, weights="yolov8n.pt"):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with open(DATASET / "annotations.yaml") as f:
        annotations = yaml.safe_load(f)["images"]

    # Recall evaluation only requires ball-positive images.
    samples = []

    for filename, info in annotations.items():
        balls = get_ball_annotations(info)

        if balls:
            samples.append((filename, balls))

    # Reproducible randomized subset for quick testing.
    rng = np.random.default_rng(42)
    rng.shuffle(samples)

    if limit is not None:
        samples = samples[:limit]

    model = YOLO(weights)

    # COCO weights: class 32 "sports ball". Fine-tuned weights: single class 0 "ball".
    ball_class = 0 if len(model.names) == 1 else BALL_CLASS
    assert "ball" in model.names[ball_class]

    false_positives = 0

    rows = []

    print(f"Evaluating {len(samples)} ball-positive images")

    for index, (filename, balls) in enumerate(samples, start=1):

        image_path = DATASET / "images" / filename
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Could not load {image_path}")

        result = model.predict(
            source=image,
            classes=[ball_class],
            conf=CONF_THRESHOLD,
            imgsz=640,
            device="cpu",
            verbose=False,
        )[0]

        predictions = result.boxes.xyxy.cpu().numpy()

        matches = match_boxes(balls, predictions)
        false_positives += len(predictions) - len(matches)

        for i, gt in enumerate(balls):

            gx, gy, gd = box_geometry(gt["box"])

            row = {
                "image": filename,
                "diameter_px": gd,
                "gt_center_x": gx,
                "gt_center_y": gy,
                "gt_radius_px": gd / 2,
                "blurred": gt["blurred"],
                "concealed": gt["concealed"],
                "detected": i in matches,
                "iou": np.nan,
                "confidence": np.nan,
                "error_x_px": np.nan,
                "error_y_px": np.nan,
                "center_error_px": np.nan,
                "radius_error_px": np.nan,
            }

            if i in matches:
                j, iou = matches[i]

                px, py, pdia = box_geometry(predictions[j])

                dx = px - gx
                dy = py - gy

                row.update({
                    "iou": iou,
                    "confidence": float(result.boxes.conf[j]),
                    "error_x_px": dx,
                    "error_y_px": dy,
                    "center_error_px": np.hypot(dx, dy),
                    "radius_error_px": (pdia - gd) / 2,
                })

            rows.append(row)

        if index % 25 == 0 or index == len(samples):
            print(f"Processed {index}/{len(samples)} images")

    df = pd.DataFrame(rows)
    tp = int(df["detected"].sum())
    # Ball-positive images only, so this is an optimistic precision.
    print(f"Unmatched predictions (false positives): {false_positives}")
    print(f"Precision on ball-positive images: {100 * tp / max(tp + false_positives, 1):.1f}%")
    return df


def generate_results(df, weights="yolov8n.pt"):
    df["size_bin"] = pd.cut(
        df["diameter_px"],
        bins=SIZE_BINS,
        labels=SIZE_LABELS,
        right=False,
    )

    df["missed"] = ~df["detected"]

    df.to_csv(OUTPUT / "ball_detection_results.csv", index=False)

    summary = df.groupby("size_bin", observed=False).agg(
        total=("detected", "size"),
        detected=("detected", "sum"),
        missed=("missed", "sum"),
        mean_center_error_px=("center_error_px", "mean"),
        mean_radius_error_px=("radius_error_px", "mean"),
    )

    summary["miss_rate_pct"] = (
        100 * summary["missed"] / summary["total"]
    )

    summary.to_csv(OUTPUT / "miss_rate_by_size.csv")

    print("\nMiss rate by ball diameter:")
    print(summary.to_string())

    print(f"\nTotal balls: {len(df)}")
    print(f"Detected: {df['detected'].sum()}")
    print(f"Missed: {df['missed'].sum()}")
    print(f"Overall miss rate: {100 * df['missed'].mean():.2f}%")

    print(
        f"Mean center error: "
        f"{df['center_error_px'].mean():.2f} px"
    )

    valid = summary[summary["total"] > 0]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.bar(
        valid.index.astype(str),
        valid["miss_rate_pct"],
        color="steelblue",
        edgecolor="black",
        alpha=0.85,
    )

    for bar, (_, row) in zip(bars, valid.iterrows()):
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2,
            f"{height:.1f}%\nn={int(row['total'])}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xlabel("Ground-truth ball diameter (pixels)")
    ax.set_ylabel("Detection miss rate (%)")
    ax.set_title("YOLOv8n Ball Detection on TORSO-21 Real Test Images")
    ax.set_ylim(0, 115)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.01,
        f"{Path(weights).name} | Confidence >= 0.25 | IoU >= 0.50",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        OUTPUT / "miss_rate_vs_ball_size.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of images for preliminary testing",
    )

    parser.add_argument("--weights", default="yolov8n.pt",
                        help="yolov8n.pt (COCO) or fine-tuned best.pt")
    parser.add_argument("--out", default="results",
                        help="output folder name, e.g. results_finetuned")
    args = parser.parse_args()

    OUTPUT = Path(__file__).resolve().parent / args.out

    df = evaluate(limit=args.limit, weights=args.weights)
    generate_results(df, weights=args.weights)
