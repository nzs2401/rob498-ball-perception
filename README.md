# rob498-ball-perception

**Does the shape of 3D ball-perception error matter for humanoid kicking?**
ROB 498/599 3D Robot Perception, Fall 2026.

We measure the 3D ball-localization error of the open-source Bit-Bots RoboCup stack,
propagate it through the Pi Plus kinematic chain into the stance-foot frame, and test
whether the measured error behaves differently from the isotropic Gaussian noise used
to train kicking policies, at equal overall size.

Real detector error comes from the TORSO-21 dataset; geometry and kinematics are
simulated from the Bit-Bots Pi Plus URDF and MuJoCo camera model. No robot hardware is used.

## Headline results

| Result | Value |
|---|---|
| Detector miss rate on TORSO-21 real test, COCO YOLOv8n → fine-tuned | 37.9% → 2.4% |
| Ground-plane (M2) foot-frame RMS error at 0.3 / 1.1 / 2.1 / 4 m | 1.3 / 4.8 / 14.8 / 55 cm |
| M2 error shape | 2–4× longer along the line of sight than across it; bias under 8% of size |
| Contact success at equal size, M2, ball at 1 m, solid zone (±3.5 cm lateral) | N1 65%, N2 74% |
| Same, graze zone (±11.2 cm lateral) | N1 88%, N2 78% |

N1 is an isotropic zero-mean Gaussian; N2 is the measured error. Shape matters by about
10 percentage points, and its direction depends on the contact zone.

## Layout

| Folder | Contents |
|---|---|
| [detector/](detector/) | TORSO-21 evaluation, fine-tuning, before/after comparison |
| [foot_frame/](foot_frame/) | Kinematic chain, four localization methods, sweep, tolerance analysis, video |
| [lever_arm/](lever_arm/) | Isolated lever-arm check (`lever_arm.py`); `integrated_sweep.py` is superseded |
| [BallRecognition/](BallRecognition/) | Stereo ORB triangulation draft; not used in the results |

## Reproducing the figures

```bash
pip install numpy pandas matplotlib ultralytics opencv-python pyyaml
```

Run each line from the folder shown. The fine-tuned weights are in
`detector/weights/torso21_ball_best.pt`, so retraining is optional.

| Figure | Folder | Command | Output |
|---|---|---|---|
| Lever-arm check | `lever_arm` | `python lever_arm.py` | `lever_arm.png` |
| Detector before/after | `detector` | `python compare_detectors.py` | `results_finetuned/miss_rate_before_after.png` |
| Error vs range, ellipses, error by cause, lever-arm check, comparison with literature noise | `foot_frame` | `python foot_frame_sweep.py --detector ../detector/results_finetuned --tag finetuned` | `results_finetuned/error_*.png`, `sweep.csv`, `error_model.json`, `lever_arm_check.csv` |
| N1 vs N2 curves, error shape, forward-tolerance sweep | `foot_frame` | `python tolerance.py --detector ../detector/results_finetuned --tag finetuned` | `results_finetuned/tolerance_solid_*.png`, `error_shape_M2.png`, `forward_tolerance_sweep.png` |
| N1 vs N2, graze zone | `foot_frame` | same, with `--zone graze` | `results_finetuned/tolerance_graze_*.png` |
| Kick outcome by cause | `foot_frame` | `python failure_causes.py --detector ../detector/results_finetuned --tag finetuned` | `results_finetuned/failure_causes_M2.png` |
| Video animation | `foot_frame` | `python make_video.py --detector ../detector/results_finetuned --tag finetuned` | `results_finetuned/pipeline.gif` (`.mp4` if ffmpeg is installed) |

Omitting `--detector` and `--tag` gives the COCO-detector baseline in `foot_frame/results/`.

## Changes since the checkpoint

The checkpoint feedback asked for three things, all done: fine-tune the detector before
calling dropout dominant, implement the foot-frame chain, and run the N1 vs N2 comparison.

Findings:

- **Detector.** YOLOv8n fine-tuned on the TORSO-21 training split (30 epochs). Miss rate on
  the test split went from 37.9% to 2.4%.
- **Foot-frame chain.** Every estimate is a 3D point carried from camera to head to torso
  to stance foot, using the Bit-Bots Pi Plus URDF.
- **Error by method** (RMS at 2.1 m): M1 12.8 cm, M2 14.8 cm, M3a 3.7 cm, M3b 4.2 cm.
- **Cause.** M2 is limited by joint-angle error, M1 by detector pixel error. A better
  detector does not help M2.
- **Lever arm.** Monte Carlo matches the formula for a camera rotating about its own
  center, but is 9–12% above it in the full chain, because the lens sits about 10 cm from
  the head-pitch axis.

Corrections to the checkpoint report:

- **Dropout claim withdrawn.** The 38% miss rate came from the COCO-pretrained detector.
- **Checkpoint Figure 2 replaced.** The old sweep ignored head pitch when converting depth
  to range, which gave the depth methods a spurious bias of up to 70 cm.
- **Camera.** Now 672×376 with f = 362.65 px from the Bit-Bots model, not 1280×720 with 1200 px.
- **Depth noise.** k = 0.005 m⁻¹ from the ZED Mini datasheet, not an unsourced 0.001.
- **Joint noise.** Added head-pan and torso-roll error.

## Assumed, not measured

- Joint-noise levels: 1° head pitch and pan, 0.3° torso pitch and roll.
- Forward contact tolerance of ±5 cm.
- The literature noise of Wang et al. (std = 0.124·d + 0.149) is read as meters and per
  axis; the paper states neither.
- All geometry is simulated. Only the detector error is real.

Sources for every geometric value and the full list of assumptions are in
[foot_frame/README.md](foot_frame/README.md).
