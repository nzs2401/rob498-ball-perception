# Foot-frame sweep and tolerance analysis

Replaces `lever_arm/integrated_sweep.py`, whose scalar range conversion gave the
depth-oracle method a spurious bias of up to 70 cm. Here every estimate is a 3D point
carried through the chain stance foot → torso → head → camera, and errors are 2D
vectors in the stance-foot frame.

```bash
pip install numpy pandas matplotlib
python foot_frame_sweep.py     # error model, figures, results/sweep.csv
python tolerance.py            # N1 vs N2 contact-success curves
```

After fine-tuning the detector (see `../detector/finetune_detector.py`):

```bash
python foot_frame_sweep.py --detector ../detector/results_finetuned --tag finetuned
python tolerance.py        --detector ../detector/results_finetuned --tag finetuned
```

| File | What it does |
|---|---|
| `sim.py` | Kinematic chain, camera, detector error model, methods M1 / M2 / M3a / M3b |
| `foot_frame_sweep.py` | 20 ranges × 3 bearings × 4 head modes × 3000 samples; fits the error model |
| `tolerance.py` | Contact-zone success for N1 (isotropic Gaussian) vs N2 (measured) at equal RMS size; error-shape figure; forward-tolerance sweep |
| `failure_causes.py` | Kick outcome by cause (out of view, dropout, missed contact) per head mode and range band |
| `make_video.py` | Animation of the camera view and foot-frame error ellipse for the presentation video |

## Modelling choices to state in the report

- **Geometry source.** Link offsets, head-pitch limit (57.9°), stereo baseline (63 mm) and
  foot width (7 cm) are from the Bit-Bots Pi Plus URDF, legs straight, left stance foot,
  left ZED lens. Camera intrinsics (672×376, f = 362.65 px) are from the Bit-Bots MuJoCo
  model. `--camera checkpoint` restores the 1280×720, f = 1200 px camera of the checkpoint.
- **Contact zone.** `--zone solid` (default): ball centre within the foot width, ±3.5 cm.
  `--zone graze`: foot touches the ball at all, ±11.2 cm. Forward tolerance ±5 cm is an
  assumption. The sign of the N1 vs N2 gap depends on the zone, so report both.
- **Depth noise.** k = 0.005 m⁻¹ in σ_Z = k·Z², from the Stereolabs ZED Mini datasheet
  (63 mm baseline, matching the URDF): depth accuracy < 1.5% at 3 m (2018 sheet), < 1.0% at
  2 m and < 1.8% at 4 m (current sheet), read as 1σ. The checkpoint used 0.001.
- **Literature noise (N1).** Wang et al. (arXiv:2511.03996) train with zero-mean Gaussian
  ball-position noise of std 0.124·d + 0.149 and a 90% detection probability; Xu et al.
  (arXiv:2512.06571) use isotropic Gaussian noise scaled by ball velocity and give no
  constants. Both are isotropic, which is what N1 models. **Check these values in the
  papers before citing them**; they were read from the arXiv HTML, not verified by hand.
- **Believed vs true pose.** The image is formed with perturbed joint angles; back-projection
  uses the nominal ones.
- **Pose noise (assumed).** Head pitch 1°, head pan 1°, torso pitch 0.3°, torso roll 0.3°. Pan and roll
  were not in the checkpoint; set them to 0 in `sim.Robot` to reproduce it.
- **Detector error.** Signed centre and radius errors from TORSO-21 are resampled jointly,
  relative to ball diameter, within the size bin of the simulated ball.
- **Head modes.** `track` points the head at the ball. Fixed pitches 0°/15°/30° still pan
  toward the ball; a ball outside the image counts as lost.
- **Equal size.** RMS of the 2D error including bias. N2 is the measured sample cloud
  rescaled; N1 is a zero-mean isotropic Gaussian with the same RMS.

## Findings worth stating

- **Bearing.** In the line-of-sight frame the error model does not depend on bearing: adding a
  bearing term leaves the fit residuals unchanged. Bearing only rotates the ellipse in the foot frame.
- **Forward tolerance.** For M2 with the solid zone, N2 beats N1 at every forward tolerance from
  ±2 to ±15 cm. With the graze zone at 1 m, N2 is about 10 points worse up to ±5 cm and equal by ±10 cm.
- **Failure causes (M2, fine-tuned detector, solid zone).** With a tracking head: 99% contact under
  0.6 m, 54% at 0.6–2 m, 8% beyond 2 m; almost all failures are missed contact from joint-angle
  error, and dropout is 1–5%. With a fixed head pitch of 0° or 15° the ball is never in view under 0.6 m.
- **Lever arm.** With head-pitch noise only, the Monte Carlo spread of M2 is about 10% above the
  first-order formula (h² + x²)/h·σ from 0.5 m outward (`lever_arm_check.csv`). The formula assumes
  the camera rotates about its own centre; on the Pi Plus it sits about 10 cm from the pitch axis and
  drops as the head tilts. Bias grows to 6 cm at 4 m.
- **Measured vs literature noise.** At 1 m, Wang et al.'s training noise (27 cm per axis) is far
  larger than the measured M2 spread (4.5 cm along, 1.9 cm across the line of sight); it grows
  linearly with range where the measured error grows quadratically (`error_vs_literature.png`).
- **Small-ball radius bias.** M1 underestimates range by 19–26 cm beyond 3 m because the fine-tuned
  detector draws 10–20 px balls about half a pixel too large (38 test detections).
