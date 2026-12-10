"""
Foot-frame ball-localization simulation.

Everything is a 3D point pushed through the full kinematic chain
    stance foot -> torso -> head -> camera
so that head pitch, pan and bearing are handled exactly (no scalar shortcuts).

Frames
  foot   : origin at the stance-foot sole centre on the ground, x forward, y left, z up
  torso  : above the hips, same axes as foot when standing upright
  head   : after neck pan (about z) and tilt (about y, positive = look down)
  camera : optical frame, z forward, x right, y down

The robot *believes* the nominal joint angles. The image is formed with the true
(perturbed) pose, and every method back-projects with the believed pose. The
difference between the two is what creates the lever-arm error.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DETECTOR_DIR = Path(__file__).resolve().parent.parent / "detector" / "results"
SIZE_BINS = [0, 10, 20, 40, 80, np.inf]          # must match evaluate_detector.py
SIZE_LABELS = ["0-10", "10-20", "20-40", "40-80", "80+"]
METHODS = ["M1", "M2", "M3a", "M3b"]
# Ball-position noise injected in training by Wang et al., "Learning Vision-Driven
# Reactive Soccer Skills for Humanoid Robots" (arXiv:2511.03996, perception modelling):
# zero-mean Gaussian with std = 0.124*d + 0.149 (d = distance to the ball, metres),
# 90% detection probability inside the FOV. VERIFY against the paper before citing.
LITERATURE_N1_STD = (0.124, 0.149)   # slope per metre, offset (m)

METHOD_NAMES = {
    "M1": "M1 known size",
    "M2": "M2 ground plane",
    "M3a": "M3a depth oracle",
    "M3b": "M3b realistic depth",
}


@dataclass
class Robot:
    """Geometry and noise.

    Link offsets are from the Bit-Bots Pi Plus URDF
    (bitbots_main: src/bitbots_robot/piplus_description/urdf/pi_plus_22dof.urdf.xacro),
    legs straight (all leg joints zero), left foot as the stance foot, left ZED
    lens as the camera. Camera intrinsics are the head camera of the Bit-Bots
    MuJoCo model (bitbots_mujoco_sim/xml/pi_plus.xml).
    """
    # --- kinematic chain (m) -------------------------------------------------
    # l_sole -> base_link: sum of hip/thigh/calf/ankle/sole joint origins
    torso_x: float = 0.00035
    torso_y: float = -0.0815          # torso is to the right of the left stance foot
    torso_height: float = 0.3759
    # base_link -> head pitch axis (head_yaw_joint + head_pitch_joint)
    neck_x: float = 0.014
    neck_y: float = -0.00026667
    neck_height: float = 0.2256       # 0.1981 + 0.0275
    # head pitch axis -> left optical centre (camera_joint + camera_joint_left)
    cam_forward: float = 0.078925
    cam_left: float = 0.0293519
    cam_up: float = 0.058472
    head_pitch_max_deg: float = 57.9  # head_pitch_joint upper limit, 1.01 rad
    stereo_baseline: float = 0.063    # distance between the two optical frames
    # --- camera --------------------------------------------------------------
    focal_px: float = 362.65
    width: int = 672
    height: int = 376
    # --- ball ----------------------------------------------------------------
    ball_radius: float = 0.0765       # soccer_ipm.yaml: ball_diameter 0.153
    # --- pose noise, std (deg): ASSUMPTIONS, not from the repo ----------------
    head_pitch_std: float = 1.0
    head_pan_std: float = 1.0         # same servo class as pitch; set 0 to match the checkpoint
    torso_pitch_std: float = 0.3
    torso_roll_std: float = 0.3
    # --- depth noise for M3b: sigma_Z = k Z^2 ---------------------------------
    # Stereolabs ZED Mini (63 mm baseline) datasheet: depth accuracy < 1.5% at 3 m
    # (2018 sheet), < 1.0% at 2 m and < 1.8% at 4 m (current sheet). Read as 1-sigma
    # bounds these give k = 0.015*3/9 = 0.005, 0.005 and 0.0045 m^-1.
    depth_k: float = 0.005

    @property
    def camera_height(self):
        return self.torso_height + self.neck_height + self.cam_up

    @classmethod
    def checkpoint_camera(cls, **kw):
        """The 1280x720, f=1200 px camera assumed in the checkpoint report."""
        return cls(focal_px=1200.0, width=1280, height=720, **kw)


# ─── SE(3) helpers, vectorised over N samples ───────────────────────────────

def _rot(axis, a):
    a = np.atleast_1d(np.asarray(a, dtype=float))
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    rows = {
        "x": [[o, z, z], [z, c, -s], [z, s, c]],
        "y": [[c, z, s], [z, o, z], [-s, z, c]],
        "z": [[c, -s, z], [s, c, z], [z, z, o]],
    }[axis]
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)   # (N,3,3)


# camera optical axes expressed in the head frame: x_c=-y_h, y_c=-z_h, z_c=x_h
R_HEAD_CAM = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def camera_pose(robot, pan, tilt, torso_pitch=0.0, torso_roll=0.0):
    """Pose of the camera in the foot frame: returns R (N,3,3), t (N,3)."""
    R_ft = _rot("y", torso_pitch) @ _rot("x", torso_roll)
    t_ft = np.array([robot.torso_x, robot.torso_y, robot.torso_height])
    R_th = _rot("z", pan) @ _rot("y", tilt)
    t_th = np.array([robot.neck_x, robot.neck_y, robot.neck_height])
    t_hc = np.array([robot.cam_forward, robot.cam_left, robot.cam_up])

    R_fh = R_ft @ R_th
    t_fh = t_ft + R_ft @ t_th
    R_fc = R_fh @ R_HEAD_CAM
    t_fc = t_fh + R_fh @ t_hc
    return R_fc, t_fc


def tracking_angles(robot, ball_foot):
    """Pan/tilt that centre the ball in the image, within the head-pitch limit."""
    pan, tilt = 0.0, 0.0
    for _ in range(6):                       # fixed-point: camera position depends on the angles
        R, t = camera_pose(robot, pan, tilt)
        d = ball_foot - t[0]
        fwd = R[0][:, 2]                     # optical axis in the foot frame
        pan += np.arctan2(d[1], d[0]) - np.arctan2(fwd[1], fwd[0])
        tilt = np.arctan2(-d[2], np.hypot(d[0], d[1]))
        tilt = min(tilt, np.deg2rad(robot.head_pitch_max_deg))
    return pan, tilt


# ─── Detector error model (from TORSO-21 evaluation CSVs) ───────────────────

class DetectorModel:
    """Miss rate and signed pixel errors by ball size.

    Errors are stored relative to the ball diameter and resampled jointly
    (bootstrap), so bias and correlation between centre and radius error
    survive, and the error scales with the simulated ball size.
    """

    def __init__(self, results_dir=DETECTOR_DIR):
        det = pd.read_csv(Path(results_dir) / "ball_detection_results.csv")
        b = pd.cut(det["diameter_px"], bins=SIZE_BINS, labels=SIZE_LABELS, right=False)
        self.miss, self.rel_err = {}, {}
        for lab in SIZE_LABELS:
            rows = det[b == lab]
            hit = rows[rows["detected"].astype(bool)]
            self.miss[lab] = 1.0 - len(hit) / len(rows) if len(rows) else np.nan
            self.rel_err[lab] = (
                hit[["error_x_px", "error_y_px", "radius_error_px"]].to_numpy()
                / hit[["diameter_px"]].to_numpy()
            )
        # empty bins borrow from the nearest populated one
        filled = [l for l in SIZE_LABELS if len(self.rel_err[l])]
        for i, lab in enumerate(SIZE_LABELS):
            if not len(self.rel_err[lab]):
                src = min(filled, key=lambda l: abs(SIZE_LABELS.index(l) - i))
                self.miss[lab], self.rel_err[lab] = self.miss[src], self.rel_err[src]
        self.overall_miss = 1.0 - det["detected"].astype(bool).mean()

    def sample(self, diameter_px, n, rng):
        """Returns detected (n,), and du, dv, dr in pixels (n,)."""
        lab = SIZE_LABELS[int(np.clip(np.searchsorted(SIZE_BINS, diameter_px, "right") - 1, 0, 4))]
        detected = rng.random(n) >= self.miss[lab]
        e = self.rel_err[lab][rng.integers(len(self.rel_err[lab]), size=n)] * diameter_px
        return detected, e[:, 0], e[:, 1], e[:, 2]


# ─── One pose, N Monte Carlo samples ────────────────────────────────────────

def simulate_pose(robot, detector, range_m, bearing_deg, head="track", n=3000, rng=None,
                  noise="all", dropout=True):
    """Simulate one ball position.

    range_m, bearing_deg : ball position in the foot frame (polar, on the ground)
    head  : "track" (head points at the ball) or a fixed head pitch in degrees
            (pan still turns toward the ball, otherwise +-30 deg bearings leave the 56 deg FOV)
    noise : "all", "detector" (pixel + depth-sensor error only), "pose" (joint error only), "none"

    Returns dict with
      true_xy   (2,)       ball position in the foot frame
      err       {method: (n,2)}  estimated - true, foot-frame x/y; NaN where lost
      lost      {method: (n,) bool}
      in_view   bool       ball centre inside the image at the nominal pose
      clipped   bool       ball outline cut by the image border
      detected  (n,) bool
      los       (2,)       unit vector camera -> ball on the ground (radial direction)
      diameter_px float
      px        detected ball in the image (u, v, r per sample) and nominal truth (u0, v0, r0)
    """
    rng = rng or np.random.default_rng()
    R = robot.ball_radius
    b = np.deg2rad(bearing_deg)
    ball = np.array([range_m * np.cos(b), range_m * np.sin(b), R])

    pan, tilt = tracking_angles(robot, ball)       # pan always follows the ball
    if head != "track":
        tilt = np.deg2rad(float(head))

    use_pose = noise in ("all", "pose")
    use_det = noise in ("all", "detector")
    d2r = np.deg2rad
    z = np.zeros(n)
    e_tilt = rng.normal(0, d2r(robot.head_pitch_std), n) if use_pose else z
    e_pan = rng.normal(0, d2r(robot.head_pan_std), n) if use_pose else z
    e_tp = rng.normal(0, d2r(robot.torso_pitch_std), n) if use_pose else z
    e_tr = rng.normal(0, d2r(robot.torso_roll_std), n) if use_pose else z

    # believed (nominal) pose and true (perturbed) pose
    Rb, tb = camera_pose(robot, pan, tilt)
    Rb, tb = Rb[0], tb[0]
    Rt, tt = camera_pose(robot, pan + e_pan, tilt + e_tilt, e_tp, e_tr)

    # nominal projection decides visibility and ball size
    pc0 = Rb.T @ (ball - tb)
    f, cx, cy = robot.focal_px, robot.width / 2, robot.height / 2
    u0, v0 = f * pc0[0] / pc0[2] + cx, f * pc0[1] / pc0[2] + cy
    r0 = f * R / pc0[2] if pc0[2] > 0 else np.inf
    in_view = bool(pc0[2] > 0 and 0 <= u0 < robot.width and 0 <= v0 < robot.height)
    clipped = bool(in_view and (u0 < r0 or v0 < r0 or u0 > robot.width - r0 or v0 > robot.height - r0))
    diam = 2 * r0

    # true projection per sample
    pc = np.einsum("nji,nj->ni", Rt, ball - tt)            # R^T (p - t)
    Zc = pc[:, 2]
    u = f * pc[:, 0] / Zc + cx
    v = f * pc[:, 1] / Zc + cy
    r = f * R / Zc

    if in_view and use_det:
        detected, du, dv, dr = detector.sample(diam, n, rng)
    else:
        detected, du, dv, dr = np.ones(n, bool), z, z, z
    if not dropout:
        detected = np.ones(n, bool)
    detected &= in_view
    u, v, r = u + du, v + dv, np.maximum(r + dr, 0.5)

    ray_c = np.stack([(u - cx) / f, (v - cy) / f, np.ones(n)], axis=1)   # z-normalised ray
    ray_f = np.einsum("ij,nj->ni", Rb, ray_c)                            # in foot frame

    def to_foot(depth):                      # point at optical-axis depth -> foot frame
        return tb + ray_f * depth[:, None]

    est = {}
    est["M1"] = to_foot(f * R / r)                                       # Z = fR/r
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (R - tb[2]) / ray_f[:, 2]                                    # ray ∩ plane z=R
    m2 = tb + ray_f * s[:, None]
    m2[~((ray_f[:, 2] < 0) & (s > 0) & (s < 30))] = np.nan               # at/above horizon
    est["M2"] = m2
    est["M3a"] = to_foot(Zc)
    est["M3b"] = to_foot(Zc + (rng.normal(0, robot.depth_k * Zc**2) if use_det else 0.0))

    err, lost = {}, {}
    for m in METHODS:
        e = est[m][:, :2] - ball[:2]
        bad = ~detected | ~np.isfinite(e).all(axis=1)
        e[bad] = np.nan
        err[m], lost[m] = e, bad

    los = ball[:2] - tb[:2]
    los /= np.linalg.norm(los)
    return dict(true_xy=ball[:2], err=err, lost=lost, in_view=in_view, clipped=clipped,
                detected=detected, los=los, diameter_px=diam,
                px=dict(u=u, v=v, r=r, u0=u0, v0=v0, r0=r0), pan=pan, tilt=tilt)


def radial_tangential(err, los):
    """Rotate foot-frame x/y errors into (along line of sight, across it)."""
    perp = np.array([-los[1], los[0]])
    return err[:, 0] * los[0] + err[:, 1] * los[1], err[:, 0] * perp[0] + err[:, 1] * perp[1]
