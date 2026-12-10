# Lever Arm Analysis

> **Superseded:** `integrated_sweep.py` has a geometry bug (range conversion ignores head pitch). Use `../foot_frame/` for the four-method comparison. `lever_arm.py` is still valid.

Two scripts for analyzing how head-pitch error propagates to ground-plane ball position error (M2 method).

## Quick Start

```bash
cd rob498-ball-perception/lever_arm

# Figure 1: Pure lever-arm validation (head-pitch noise only)
python lever_arm.py

# Figure 2: Integrated sweep (detector error + head/torso noise, all 4 methods)
python integrated_sweep.py
```

Outputs go to `integrated_results/`.

---

## Scripts

### `lever_arm.py` — Figure 1 (Lever-Arm Check)
**Purpose:** Validate analytic formula `σ_x ≈ (h² + x²)/h · σ_θ` against Monte Carlo.

**What it does:**
- Pure head-pitch noise (1° std), no detector error
- 20,000 samples per distance (0.3–4 m)
- Plots MC std (dots), analytic (line), MC bias (dashed)
- Saves `lever_arm.png`

**Key parameters (top of file):**
```python
CAMERA_HEIGHT = 0.660      # m, Pi Plus URDF
BALL_RADIUS = 0.0765       # m, KidSize ball
PITCH_STD_DEG = 1.0        # deg, head-pitch noise
N_SAMPLES = 20000
DISTANCES = np.linspace(0.3, 4.0, 38)
```

---

### `integrated_sweep.py` — Figure 2 (Full Perception Sweep)
**Purpose:** Propagate real detector error + head/torso noise through all 4 localization methods.

**What it does:**
1. Loads detector stats from `../detector/results/` (TORSO-21 YOLOv8n miss rate + pixel errors by ball size)
2. Simulates camera at 180 poses: 20 ranges × 3 bearings (±30°) × 3 head pitches (0°, 15°, 30°)
3. Monte Carlo per pose: samples detector dropout + pixel noise + head-pitch (1°) + torso-tilt (0.3°)
4. Runs 4 methods:
   - **M1 Known Size:** `Z = f·R/r`
   - **M2 Ground Plane:** Ray–ground intersection (Bit-Bots method)
   - **M3a Depth Oracle:** Perfect depth
   - **M3b Realistic Depth:** Stereo-like noise `σ_Z = k·Z²`
5. Aggregates bias, std, dropout vs range
6. Saves `integrated_results/error_vs_range.png` + CSV

**Dependencies:**
```bash
pip install numpy pandas matplotlib
```

**Inputs (auto-loaded):**
- `../detector/results/miss_rate_by_size.csv`
- `../detector/results/ball_detection_results.csv`

**Outputs:**
- `integrated_results/integrated_sweep_results.csv`
- `integrated_results/error_vs_range.png`
- `integrated_results/detector_miss_rate.png`

---

## Key Parameters (top of `integrated_sweep.py`)

```python
@dataclass
class RobotParams:
    camera_height: float = 0.660
    ball_radius: float = 0.0765
    focal_length_px: float = 1200.0
    image_width: int = 1280
    image_height: int = 720
    pitch_std_deg: float = 1.0
    torso_tilt_std_deg: float = 0.3

cfg = SweepConfig(
    ranges_m=np.linspace(0.3, 4.0, 20),
    bearings_deg=np.array([-30, 0, 30]),
    head_pitches_deg=np.array([0, 15, 30]),
    n_samples=3000,
    seed=123,
)
```

---

## Reproducing Checkpoint Figures

| Figure | Script | Output |
|--------|--------|--------|
| Figure 1 (lever-arm validation) | `lever_arm.py` | `lever_arm.png` |
| Figure 2 (4-method error vs range) | `integrated_sweep.py` | `integrated_results/error_vs_range.png` |
| Figure 3 (detector miss rate) | `../detector/evaluate_detector.py` | `../detector/results/miss_rate_vs_ball_size.png` |

---

## Notes

- **Camera params** from Bit-Bots Pi Plus URDF + `BallRecognition/config.json`
- **Ball radius** = 0.0765 m (KidSize, 153 mm diameter)
- **Detector** = COCO-pretrained YOLOv8n on TORSO-21 real test set (not Bit-Bots native detector)
- **M2** = Bit-Bots stack's actual ground-plane projection method
- **Dropout** = detector misses (33–40% across all methods, size-dependent)