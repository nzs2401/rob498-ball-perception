"""
Lever-arm check: how head-pitch error grows into ground-plane (M2) ball error.

Compares a Monte Carlo simulation against the analytic first-order prediction
    sigma_x ~= (h_eff^2 + x^2) / h_eff * sigma_theta
where h_eff is the camera height above the ball's center plane.

Replace CAMERA_HEIGHT and BALL_RADIUS with values from the Bit-Bots robot model
and the ball used in your league before reporting results.
"""

import numpy as np
import matplotlib.pyplot as plt

# ----- Parameters (placeholders: replace with Bit-Bots / league values) -----
CAMERA_HEIGHT = 0.660         # m, Pi Plus URDF, legs straight, zero joint angles
BALL_RADIUS = 0.0765          # m, KidSize ball (0.153 m diameter, Bit-Bots soccer_ipm config)
PITCH_STD_DEG = 1.0           # deg, std of head-pitch error
N_SAMPLES = 20000             # Monte Carlo samples per distance
DISTANCES = np.linspace(0.3, 4.0, 38)  # m, true ground distance to the ball
SEED = 0

h_eff = CAMERA_HEIGHT - BALL_RADIUS   # ray hits the plane through the ball's center
sigma_theta = np.deg2rad(PITCH_STD_DEG)
rng = np.random.default_rng(SEED)


def ground_distance(depression_angle):
    """Distance along the ground where a ray at this angle below horizontal
    hits the plane at height BALL_RADIUS. Returns NaN if the ray never hits."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = h_eff / np.tan(depression_angle)
    x[depression_angle <= 0] = np.nan          # ray at or above horizon: ball "lost"
    return x


mc_std, mc_bias, lost_frac, analytic_std = [], [], [], []

for x_true in DISTANCES:
    alpha_true = np.arctan2(h_eff, x_true)                 # true angle below horizontal
    alpha_noisy = alpha_true + rng.normal(0.0, sigma_theta, N_SAMPLES)
    x_est = ground_distance(alpha_noisy)

    valid = np.isfinite(x_est) & (x_est < 50.0)            # drop rays that miss / run off
    err = x_est[valid] - x_true

    mc_std.append(err.std())
    mc_bias.append(err.mean())
    lost_frac.append(1.0 - valid.mean())
    analytic_std.append((h_eff**2 + x_true**2) / h_eff * sigma_theta)

mc_std = np.array(mc_std) * 100          # cm
mc_bias = np.array(mc_bias) * 100        # cm
analytic_std = np.array(analytic_std) * 100

# ----- Print a few values for the checkpoint text -----
print(f"h_eff = {h_eff:.3f} m, pitch std = {PITCH_STD_DEG} deg")
print(f"{'x (m)':>6} {'MC std (cm)':>12} {'analytic (cm)':>14} {'MC bias (cm)':>13} {'lost %':>7}")
for x, s, a, b, l in zip(DISTANCES, mc_std, analytic_std, mc_bias, lost_frac):
    if np.isclose(x % 0.5, 0, atol=0.05) or x in (DISTANCES[0], DISTANCES[-1]):
        print(f"{x:6.2f} {s:12.1f} {a:14.1f} {b:13.1f} {100*l:7.2f}")

# ----- Plot -----
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(DISTANCES, mc_std, "o", ms=4, label="Monte Carlo (std of error)")
ax.plot(DISTANCES, analytic_std, "-", label=r"Analytic: $(h^2+x^2)/h \cdot \sigma_\theta$")
ax.plot(DISTANCES, mc_bias, "--", label="Monte Carlo bias (mean error)")
ax.set_xlabel("True ball distance on the ground (m)")
ax.set_ylabel("Ground-plane (M2) position error (cm)")
ax.set_title(f"Lever arm: {PITCH_STD_DEG:.0f}° head-pitch noise, camera height {CAMERA_HEIGHT:.2f} m")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("lever_arm.png", dpi=200)
print("Saved lever_arm.png")