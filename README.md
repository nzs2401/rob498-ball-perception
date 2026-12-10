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

Sources for every geometric value and the list of assumptions are in
[foot_frame/README.md](foot_frame/README.md).
