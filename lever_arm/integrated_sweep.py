"""
Integrated perception sweep: real detector error + lever-arm propagation.

Combines:
  1. Detector miss rate & pixel error by ball size (from TORSO-21 evaluation)
  2. Four 3D localization methods (M1 known-size, M2 ground-plane, M3a depth oracle, M3b realistic depth)
  3. Head-pitch noise → ground-plane error (lever arm)
  4. Kinematic chain: camera → head → torso → stance foot (placeholder)

Outputs error model: bias, covariance, dropout rate vs. range & bearing.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# ─── Load detector statistics ──────────────────────────────────────────────
DETECTOR_DIR = Path(__file__).parent.parent / "detector" / "results"
MISS_RATE_CSV = DETECTOR_DIR / "miss_rate_by_size.csv"
DETECTION_CSV = DETECTOR_DIR / "ball_detection_results.csv"

miss_rate_df = pd.read_csv(MISS_RATE_CSV)
detection_df = pd.read_csv(DETECTION_CSV)

# Bin edges & labels (must match evaluate_detector.py)
SIZE_BINS = [0, 10, 20, 40, 80, np.inf]
SIZE_LABELS = ["0-10", "10-20", "20-40", "40-80", "80+"]

# Build lookup tables: ball_diameter_px → (miss_rate, center_err_std, radius_err_std)
# For detected balls only
detected = detection_df[detection_df["detected"] == True].copy()
detected["size_bin"] = pd.cut(
    detected["diameter_px"], bins=SIZE_BINS, labels=SIZE_LABELS, right=False
)

error_stats = detected.groupby("size_bin", observed=False).agg(
    center_err_std_px=("center_error_px", "std"),
    radius_err_std_px=("radius_error_px", "std"),
).reindex(SIZE_LABELS)

# Fill 0-10 bin (no detections) with worst-case from 10-20
if error_stats.loc["0-10", "center_err_std_px"] != error_stats.loc["0-10", "center_err_std_px"]:
    error_stats.loc["0-10"] = error_stats.loc["10-20"]

miss_rate_lookup = dict(zip(miss_rate_df["size_bin"], miss_rate_df["miss_rate_pct"] / 100.0))
center_err_lookup = error_stats["center_err_std_px"].to_dict()
radius_err_lookup = error_stats["radius_err_std_px"].to_dict()


def get_detector_stats(diameter_px: float) -> tuple[float, float, float]:
    """Return (miss_prob, center_err_std_px, radius_err_std_px) for a ball diameter."""
    bin_idx = np.searchsorted(SIZE_BINS, diameter_px, side="right") - 1
    bin_idx = np.clip(bin_idx, 0, len(SIZE_LABELS) - 1)
    label = SIZE_LABELS[bin_idx]
    return (
        miss_rate_lookup.get(label, 1.0),
        center_err_lookup.get(label, 5.0),
        radius_err_lookup.get(label, 2.0),
    )


# ─── Robot / Camera Parameters (Bit-Bots Pi Plus placeholders) ─────────────
@dataclass
class RobotParams:
    camera_height: float = 0.660       # m, camera above ground (legs straight)
    ball_radius: float = 0.0765        # m, KidSize ball
    focal_length_px: float = 1200.0    # px, from BallRecognition/config.json
    image_width: int = 1280
    image_height: int = 720
    # Head-pitch noise (std dev)
    pitch_std_deg: float = 1.0
    # Torso tilt noise (std dev) — small
    torso_tilt_std_deg: float = 0.3


PARAMS = RobotParams()
h_eff = PARAMS.camera_height - PARAMS.ball_radius
sigma_pitch = np.deg2rad(PARAMS.pitch_std_deg)
sigma_torso = np.deg2rad(PARAMS.torso_tilt_std_deg)


# ─── 3D Localization Methods ──────────────────────────────────────────────

def method_M1_known_size(r_px: float, focal: float, R: float) -> float:
    """Range from ball radius in pixels: Z = f * R / r"""
    if r_px <= 0:
        return np.nan
    return focal * R / r_px


def method_M2_ground_plane(u_px: float, v_px: float, focal: float,
                            cx: float, cy: float, h_eff: float,
                            nominal_pitch: float = 0.0,
                            pitch_noise: float = 0.0, torso_tilt: float = 0.0) -> float:
    """
    Ground-plane ray intersection (Bit-Bots approach).
    Camera at height h_eff above ball center plane.
    Ray from pixel (u,v) intersects plane at ball center height.

    Coordinate frame: camera looks along +Z, X right, Y down.
    Ground plane is at Y = h_eff (camera is h_eff above ball center).

    Total depression angle from horizontal = nominal_pitch + ray_depression + pitch_noise + torso_tilt
    where ray_depression is the angle of the pixel relative to the optical axis.
    """
    # Normalized image coords
    x_norm = (u_px - cx) / focal
    y_norm = (v_px - cy) / focal

    # Ray depression angle relative to optical axis (camera frame)
    # Ray vector = [x_norm, y_norm, 1], depression below optical axis = atan2(y_norm, sqrt(x_norm^2 + 1))
    ray_depression = np.arctan2(y_norm, np.sqrt(x_norm**2 + 1))

    # Total depression from horizontal = nominal head pitch + ray offset + noise
    total_depression = nominal_pitch + ray_depression + pitch_noise + torso_tilt

    if total_depression <= 0:
        return np.nan  # ray points at or above horizon

    # Ground distance where ray hits plane at height h_eff
    return h_eff / np.tan(total_depression)


def method_M3a_depth_oracle(true_range: float) -> float:
    """Perfect depth (simulation ground truth)."""
    return true_range


def method_M3b_realistic_depth(true_range: float, k: float = 0.001) -> float:
    """Depth with noise growing as sigma_Z = k * Z^2 (stereo-like)."""
    sigma_z = k * true_range**2
    return np.random.normal(true_range, sigma_z)


# ─── Pixel ↔ 3D Conversion Helpers ────────────────────────────────────────

def project_ball_to_image(x: float, y: float, z: float,
                           focal: float, cx: float, cy: float) -> tuple[float, float]:
    """Project 3D point (camera frame: x right, y down, z forward) to pixel coords."""
    u = focal * x / z + cx
    v = focal * y / z + cy
    return u, v


def ball_diameter_px(range_m: float, focal: float, R: float) -> float:
    """Ball diameter in pixels at given range."""
    return 2 * focal * R / range_m


# ─── Full Monte Carlo Sweep ────────────────────────────────────────────────

@dataclass
class SweepConfig:
    ranges_m: np.ndarray          # ground distances
    bearings_deg: np.ndarray      # left/right angles
    head_pitches_deg: np.ndarray  # head pitch angles
    n_samples: int = 5000
    seed: int = 42


def run_sweep(cfg: SweepConfig, params: RobotParams = PARAMS) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    rows = []

    cx = params.image_width / 2
    cy = params.image_height / 2
    focal = params.focal_length_px
    R = params.ball_radius

    for x_true in cfg.ranges_m:
        for bearing_deg in cfg.bearings_deg:
            for head_pitch_deg in cfg.head_pitches_deg:
                # True ball position in camera frame (approx)
                # Bearing rotates around vertical axis
                bearing = np.deg2rad(bearing_deg)
                # For simplicity: ball at (x_true * sin(bearing), 0, x_true * cos(bearing))
                # Camera pitched down by head_pitch
                pitch = np.deg2rad(head_pitch_deg)

                # True 3D position in camera frame (z forward, x right, y down)
                # Ball center is at Y = h_eff (camera height above ball center plane)
                X_cam = x_true * np.sin(bearing)
                Y_cam = h_eff
                Z_cam = x_true * np.cos(bearing)

                # Apply head pitch rotation (camera pitched down)
                # Rotate around x-axis: y' = y*cos - z*sin, z' = y*sin + z*cos
                Y_rot = Y_cam * np.cos(pitch) - Z_cam * np.sin(pitch)
                Z_rot = Y_cam * np.sin(pitch) + Z_cam * np.cos(pitch)

                # Project to image
                u_true, v_true = project_ball_to_image(X_cam, Y_rot, Z_rot, focal, cx, cy)
                diam_px = ball_diameter_px(Z_rot, focal, R)
                r_true_px = diam_px / 2

                # Detector statistics for this ball size
                miss_prob, center_err_std, radius_err_std = get_detector_stats(diam_px)

                # Monte Carlo samples
                mc_err_M1, mc_err_M2, mc_err_M3a, mc_err_M3b = [], [], [], []
                lost_M1 = lost_M2 = lost_M3a = lost_M3b = 0

                for _ in range(cfg.n_samples):
                    # 1. Detection dropout
                    if rng.random() < miss_prob:
                        lost_M1 += 1
                        lost_M2 += 1
                        lost_M3a += 1
                        lost_M3b += 1
                        continue

                    # 2. Sample detector pixel errors
                    dx_px = rng.normal(0, center_err_std)
                    dy_px = rng.normal(0, center_err_std)
                    dr_px = rng.normal(0, radius_err_std)

                    u_noisy = u_true + dx_px
                    v_noisy = v_true + dy_px
                    r_noisy = max(1.0, r_true_px + dr_px)  # avoid zero/negative

                    # 3. Sample head-pose noise
                    pitch_noise = rng.normal(0, sigma_pitch)
                    torso_tilt = rng.normal(0, sigma_torso)

                    # --- M1: Known size ---
                    z_M1 = method_M1_known_size(r_noisy, focal, R)
                    if np.isfinite(z_M1) and z_M1 > 0:
                        # Convert back to ground distance (simplified)
                        x_M1 = z_M1 * np.cos(bearing)  # approx
                        mc_err_M1.append(x_M1 - x_true)
                    else:
                        lost_M1 += 1

                    # --- M2: Ground plane ---
                    x_M2 = method_M2_ground_plane(u_noisy, v_noisy, focal, cx, cy, h_eff,
                                                   nominal_pitch=pitch,
                                                   pitch_noise=pitch_noise, torso_tilt=torso_tilt)
                    if np.isfinite(x_M2) and x_M2 < 50:
                        mc_err_M2.append(x_M2 - x_true)
                    else:
                        lost_M2 += 1

                    # --- M3a: Depth oracle ---
                    z_M3a = method_M3a_depth_oracle(Z_rot)
                    x_M3a = z_M3a * np.cos(bearing)
                    mc_err_M3a.append(x_M3a - x_true)

                    # --- M3b: Realistic depth ---
                    z_M3b = method_M3b_realistic_depth(Z_rot)
                    if z_M3b > 0:
                        x_M3b = z_M3b * np.cos(bearing)
                        mc_err_M3b.append(x_M3b - x_true)
                    else:
                        lost_M3b += 1

                # Aggregate statistics
                def stats(err_list, lost, n_total):
                    if len(err_list) == 0:
                        return np.nan, np.nan, lost / n_total
                    arr = np.array(err_list)
                    return arr.mean(), arr.std(), lost / n_total

                bias1, std1, drop1 = stats(mc_err_M1, lost_M1, cfg.n_samples)
                bias2, std2, drop2 = stats(mc_err_M2, lost_M2, cfg.n_samples)
                bias3a, std3a, drop3a = stats(mc_err_M3a, lost_M3a, cfg.n_samples)
                bias3b, std3b, drop3b = stats(mc_err_M3b, lost_M3b, cfg.n_samples)

                rows.append({
                    "range_m": x_true,
                    "bearing_deg": bearing_deg,
                    "head_pitch_deg": head_pitch_deg,
                    "ball_diam_px": diam_px,
                    "miss_prob": miss_prob,
                    # M1
                    "M1_bias_m": bias1, "M1_std_m": std1, "M1_dropout": drop1,
                    # M2
                    "M2_bias_m": bias2, "M2_std_m": std2, "M2_dropout": drop2,
                    # M3a
                    "M3a_bias_m": bias3a, "M3a_std_m": std3a, "M3a_dropout": drop3a,
                    # M3b
                    "M3b_bias_m": bias3b, "M3b_std_m": std3b, "M3b_dropout": drop3b,
                })

    return pd.DataFrame(rows)


# ─── Analytic Lever-Arm Prediction (for M2) ────────────────────────────────

def analytic_lever_arm_std(x: float, h_eff: float, sigma_theta: float) -> float:
    """sigma_x = (h_eff^2 + x^2) / h_eff * sigma_theta"""
    return (h_eff**2 + x**2) / h_eff * sigma_theta


# ─── Plotting ──────────────────────────────────────────────────────────────

def plot_results(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Error vs range for each method (averaged over bearings, head pitches)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    methods = ["M1", "M2", "M3a", "M3b"]
    titles = ["M1: Known Size", "M2: Ground Plane", "M3a: Depth Oracle", "M3b: Realistic Depth"]

    for ax, method, title in zip(axes.flat, methods, titles):
        subset = df.groupby("range_m").agg(
            bias=(f"{method}_bias_m", "mean"),
            std=(f"{method}_std_m", "mean"),
            dropout=(f"{method}_dropout", "mean"),
        ).reset_index()

        x = subset["range_m"]
        ax.fill_between(x,
                        (subset["bias"] - subset["std"]) * 100,
                        (subset["bias"] + subset["std"]) * 100,
                        alpha=0.3, label="±1σ")
        ax.plot(x, subset["bias"] * 100, "k-", label="Bias")
        ax.plot(x, subset["std"] * 100, "r--", label="Std")
        ax2 = ax.twinx()
        ax2.plot(x, subset["dropout"] * 100, "g:", label="Dropout %")
        ax2.set_ylabel("Dropout %", color="g")
        ax2.tick_params(axis='y', labelcolor="g")

        # Analytic lever arm for M2
        if method == "M2":
            ana = analytic_lever_arm_std(x, h_eff, sigma_pitch) * 100
            ax.plot(x, ana, "c-.", label="Analytic (pitch only)")

        ax.set_title(title)
        ax.set_ylabel("Error (cm)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    axes[-1, 0].set_xlabel("True range (m)")
    axes[-1, 1].set_xlabel("True range (m)")
    fig.suptitle("3D Ball Localization Error vs Range (all bearings & head pitches)")
    fig.tight_layout()
    fig.savefig(out_dir / "error_vs_range.png", dpi=200)
    plt.close(fig)

    # Dropout vs ball size (from detector stats)
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = [label for label in SIZE_LABELS if label in miss_rate_lookup]
    rates = [miss_rate_lookup[label] * 100 for label in bins]
    ax.bar(bins, rates, color="steelblue", edgecolor="k", alpha=0.8)
    ax.set_xlabel("Ball diameter (px)")
    ax.set_ylabel("Miss rate (%)")
    ax.set_title("Detector Miss Rate by Ball Size (TORSO-21, YOLOv8n)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "detector_miss_rate.png", dpi=200)
    plt.close(fig)

    print(f"Plots saved to {out_dir}")


# ─── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = SweepConfig(
        ranges_m=np.linspace(0.3, 4.0, 20),
        bearings_deg=np.array([-30, 0, 30]),
        head_pitches_deg=np.array([0, 15, 30]),  # deg down from horizontal
        n_samples=3000,
        seed=123,
    )

    print("Running integrated sweep...")
    df = run_sweep(cfg)

    out_dir = Path(__file__).parent / "integrated_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "integrated_sweep_results.csv", index=False)
    print(f"Results saved to {out_dir / 'integrated_sweep_results.csv'}")

    plot_results(df, out_dir)

    # Print summary table
    print("\n=== Summary (averaged over bearings & head pitches) ===")
    summary = df.groupby("range_m").agg(
        M1_std=("M1_std_m", "mean"),
        M2_std=("M2_std_m", "mean"),
        M3a_std=("M3a_std_m", "mean"),
        M3b_std=("M3b_std_m", "mean"),
        M1_dropout=("M1_dropout", "mean"),
        M2_dropout=("M2_dropout", "mean"),
    ).reset_index()

    for _, row in summary.iterrows():
        print(f"  {row['range_m']:.1f}m: "
              f"M1={row['M1_std']*100:.1f}cm ({row['M1_dropout']*100:.0f}% drop) "
              f"M2={row['M2_std']*100:.1f}cm ({row['M2_dropout']*100:.0f}% drop) "
              f"M3a={row['M3a_std']*100:.1f}cm "
              f"M3b={row['M3b_std']*100:.1f}cm")