"""
Fine-tune YOLOv8n on the TORSO-21 real TRAINING split (single class: ball).

    cd ~/TORSO_21_dataset && python scripts/download_dataset.py --real --train
    python finetune_detector.py                 # ~50 epochs; use --device mps / 0 / cpu
    python evaluate_detector.py --weights runs/torso21_ball/weights/best.pt --out results_finetuned

The test split is never touched here: validation is a held-out 10% of train.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from evaluate_detector import get_ball_annotations

TRAIN = Path.home() / "TORSO_21_dataset/data/reality/train"
HERE = Path(__file__).resolve().parent


def build_yolo_dataset(val_fraction=0.1, seed=42):
    """Write YOLO label files next to the images and train/val lists."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with open(TRAIN / "annotations.yaml") as f:
        images = yaml.load(f, Loader=loader)["images"]

    labels = TRAIN / "labels"
    labels.mkdir(exist_ok=True)
    kept = []
    for name, info in images.items():
        path = TRAIN / "images" / name
        w, h = info.get("width"), info.get("height")
        if not (w and h):
            img = cv2.imread(str(path))
            if img is None:
                continue
            h, w = img.shape[:2]
        elif not path.exists():
            continue
        lines = []
        for ball in get_ball_annotations(info):
            x1, y1, x2, y2 = ball["box"]
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        # images without a ball get an empty label file: they are the negatives
        (labels / (Path(name).stem + ".txt")).write_text("\n".join(lines))
        kept.append(str(path))

    rng = np.random.default_rng(seed)
    rng.shuffle(kept)
    n_val = int(len(kept) * val_fraction)
    (HERE / "torso21_val.txt").write_text("\n".join(kept[:n_val]))
    (HERE / "torso21_train.txt").write_text("\n".join(kept[n_val:]))
    cfg = HERE / "torso21_ball.yaml"
    cfg.write_text(yaml.safe_dump({
        "train": str(HERE / "torso21_train.txt"),
        "val": str(HERE / "torso21_val.txt"),
        "names": {0: "ball"},
    }))
    print(f"{len(kept) - n_val} train / {n_val} val images")
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--device", default=None, help="e.g. 0, mps, cpu (default: auto)")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    from ultralytics import YOLO

    cfg = build_yolo_dataset()
    YOLO("yolov8n.pt").train(data=str(cfg), epochs=a.epochs, imgsz=640, batch=a.batch,
                             device=a.device, project=str(HERE / "runs"), name="torso21_ball",
                             exist_ok=True, seed=0)
    print("Weights:", HERE / "runs/torso21_ball/weights/best.pt")
