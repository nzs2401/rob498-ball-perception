"""Before/after figure: miss rate by ball size, COCO YOLOv8n vs fine-tuned on TORSO-21.

    python compare_detectors.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "foot_frame"))
from style import plt, BLUE, ORANGE, INK  # noqa: E402

before = pd.read_csv(HERE / "results" / "miss_rate_by_size.csv").dropna(subset=["miss_rate_pct"])
after = pd.read_csv(HERE / "results_finetuned" / "miss_rate_by_size.csv").dropna(subset=["miss_rate_pct"])

x = np.arange(len(before))
w = 0.36
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for off, d, color, lab in ((-w / 2, before, BLUE, "COCO-pretrained YOLOv8n"),
                           (w / 2, after, ORANGE, "Fine-tuned on TORSO-21 train")):
    bars = ax.bar(x + off, d["miss_rate_pct"], w - 0.03, color=color, label=lab)
    for bar, v in zip(bars, d["miss_rate_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(x, [f"{b} px\n(n={n})" for b, n in zip(before["size_bin"], before["total"])])
ax.set_ylabel("Balls missed (%)")
ax.set_xlabel("Ground-truth ball diameter")
ax.set_ylim(0, 85)
ax.grid(axis="x", visible=False)
ax.set_title("Ball detection miss rate on the TORSO-21 real test split")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(HERE / "results_finetuned" / "miss_rate_before_after.png")
print("Saved", HERE / "results_finetuned" / "miss_rate_before_after.png")
