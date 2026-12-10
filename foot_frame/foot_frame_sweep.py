"""
Localization sweep in the stance-foot frame (replaces lever_arm/integrated_sweep.py).

For every ball position and head pose it runs M1, M2, M3a, M3b through the full
kinematic chain and records the 2D error in the foot frame: bias, covariance,
radial/tangential spread, dropout, visibility, and a per-cause ablation.

    python foot_frame_sweep.py                       # uses ../detector/results
    python foot_frame_sweep.py --detector ../detector/results_finetuned --tag finetuned

Outputs (results[_tag]/):
    sweep.csv            one row per pose x method
    error_model.json     quadratic fits vs range (tracking head)
    error_vs_range.png   radial / tangential spread and bias per method
    error_ellipses.png   2-sigma error ellipses in the foot frame
    error_by_cause.png   detector-only vs pose-only error per method
    lever_arm_check.csv  Monte Carlo vs analytic lever-arm prediction for M2
    error_vs_literature.png   measured M2 spread vs the noise model of Wang et al.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sim
from style import plt, BLUE, ORANGE, AQUA, INK, INK2

RANGES = np.linspace(0.3, 4.0, 20)
BEARINGS = [-30, 0, 30]
HEADS = ["track", 0, 15, 30]
N = 3000


def run(robot, detector, seed=123):
    rng = np.random.default_rng(seed)
    rows = []
    for rg in RANGES:
        for b in BEARINGS:
            for head in HEADS:
                o = sim.simulate_pose(robot, detector, rg, b, head, N, rng)
                abl = {k: sim.simulate_pose(robot, detector, rg, b, head, N, rng, noise=k, dropout=False)
                       for k in ("detector", "pose")}
                for m in sim.METHODS:
                    e = o["err"][m][~o["lost"][m]]
                    row = dict(method=m, range_m=rg, bearing_deg=b, head=str(head),
                               in_view=o["in_view"], clipped=o["clipped"],
                               diameter_px=o["diameter_px"], dropout=o["lost"][m].mean())
                    if len(e) > 10:
                        er, et = sim.radial_tangential(e, o["los"])
                        c = np.cov(e.T)
                        row.update(bias_x=e[:, 0].mean(), bias_y=e[:, 1].mean(),
                                   cov_xx=c[0, 0], cov_xy=c[0, 1], cov_yy=c[1, 1],
                                   bias_rad=er.mean(), std_rad=er.std(), std_tan=et.std(),
                                   rms=np.sqrt((e**2).sum(1).mean()))
                        for k, a in abl.items():
                            ea = a["err"][m][~a["lost"][m]]
                            row[f"rms_{k}_only"] = np.sqrt((ea**2).sum(1).mean()) if len(ea) else np.nan
                    rows.append(row)
    return pd.DataFrame(rows)


def fit_model(df):
    """Least-squares error model for the tracking head, per method.

    In the line-of-sight frame (radial = camera -> ball on the ground):
        q(range, bearing) = a + b*r + c*r^2 + d*r*|bearing|      (r in m, bearing in rad)
    for q in radial bias, radial std, tangential std, dropout probability.
    The foot-frame covariance is then  R(psi) diag(std_rad^2, std_tan^2) R(psi)^T,
    with psi the direction of the line of sight, so the ellipse turns with bearing
    even where d is negligible.
    """
    out = {"form": "q = a + b*r + c*r^2 + d*r*|bearing|  (r in m, bearing in rad, q in m or probability)"}
    t = df[(df["head"] == "track") & df["in_view"]]
    for m in sim.METHODS:
        g = t[t["method"] == m]
        r, be = g["range_m"].to_numpy(), np.deg2rad(g["bearing_deg"].abs().to_numpy())
        A = np.stack([np.ones_like(r), r, r**2, r * be], axis=1)
        out[m] = {}
        for col in ("bias_rad", "std_rad", "std_tan", "dropout"):
            y = g[col].to_numpy()
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            coef_nob, *_ = np.linalg.lstsq(A[:, :3], y, rcond=None)
            out[m][col] = dict(a=coef[0], b=coef[1], c=coef[2], d=coef[3],
                               rms_residual=float(np.sqrt(np.mean((A @ coef - y) ** 2))),
                               rms_residual_without_bearing=float(np.sqrt(np.mean((A[:, :3] @ coef_nob - y) ** 2))))
    return out


def lever_arm_check(robot, detector, seed=5, n=100_000):
    """M2 with head-pitch noise only: Monte Carlo spread vs first-order (h^2+x^2)/h * sigma."""
    rng = np.random.default_rng(seed)
    r1 = sim.Robot(**{**robot.__dict__, "head_pan_std": 0.0, "torso_pitch_std": 0.0, "torso_roll_std": 0.0})
    h = robot.camera_height - robot.ball_radius
    sig = np.deg2rad(robot.head_pitch_std)
    rows = []
    for rg in RANGES:
        o = sim.simulate_pose(r1, detector, rg, 0.0, "track", n, rng, noise="pose", dropout=False)
        er, _ = sim.radial_tangential(o["err"]["M2"], o["los"])
        _, tc = sim.camera_pose(r1, o["pan"], o["tilt"])
        x = np.linalg.norm(o["true_xy"] - tc[0][:2])          # ground distance camera -> ball
        ana = (h**2 + x**2) / h * sig
        rows.append(dict(range_m=rg, camera_ground_dist_m=x, mc_std_m=np.nanstd(er), analytic_std_m=ana,
                         mc_over_analytic=np.nanstd(er) / ana, mc_bias_m=np.nanmean(er)))
    return pd.DataFrame(rows)


def plot_vs_literature(df, path):
    t = df[(df["head"] == "track") & df["in_view"] & (df["method"] == "M2")]
    g = t.groupby("range_m").mean(numeric_only=True)
    a, b = sim.LITERATURE_N1_STD
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.plot(g.index, 100 * (a * g.index + b), color=INK, label="Wang et al. training noise, per axis (isotropic)")
    ax.plot(g.index, 100 * g["std_rad"], color=BLUE, label="measured M2, along line of sight")
    ax.plot(g.index, 100 * g["std_tan"], color=ORANGE, label="measured M2, across line of sight")
    ax.set_xlabel("Ball range (m)")
    ax.set_ylabel("Error standard deviation (cm)")
    ax.set_ylim(0, None)
    ax.set_title("Measured error vs the noise used to train a kicking policy")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_error_vs_range(df, robot, path):
    t = df[(df["head"] == "track") & df["in_view"]]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
    for ax, m in zip(axes, sim.METHODS):
        g = t[t["method"] == m].groupby("range_m").mean(numeric_only=True)
        ax.plot(g.index, 100 * g["std_rad"], color=BLUE, label="spread along line of sight")
        ax.plot(g.index, 100 * g["std_tan"], color=ORANGE, label="spread across line of sight")
        ax.plot(g.index, 100 * g["bias_rad"].abs(), color=AQUA, label="|bias| along line of sight")
        if m == "M2":
            h = robot.camera_height - robot.ball_radius
            sig = np.deg2rad(np.hypot(robot.head_pitch_std, robot.torso_pitch_std))
            ax.plot(g.index, 100 * (h**2 + g.index**2) / h * sig, color=INK2, lw=1, ls="--",
                    label="analytic lever arm")
        ax.set_yscale("log")
        ax.set_ylim(0.01, 100)
        ax.set_title(sim.METHOD_NAMES[m])
        ax.set_xlabel("Ball range from stance foot (m)")
    axes[0].set_ylabel("Foot-frame error (cm, log scale)")
    h_, l_ = axes[1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ellipses(df, path, methods=("M1", "M2")):
    t = df[(df["head"] == "track") & df["in_view"]]
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.2), sharex=True, sharey=True)
    ang = np.linspace(0, 2 * np.pi, 100)
    circ = np.stack([np.cos(ang), np.sin(ang)])
    for ax, m in zip(np.atleast_1d(axes), methods):
        g = t[(t["method"] == m)]
        for rg in RANGES[[1, 4, 7, 10, 13, 16, 19]]:
            for _, r in g[np.isclose(g["range_m"], rg)].iterrows():
                b = np.deg2rad(r["bearing_deg"])
                c = np.array([rg * np.cos(b), rg * np.sin(b)])
                L = np.linalg.cholesky([[r["cov_xx"], r["cov_xy"]], [r["cov_xy"], r["cov_yy"]]])
                xy = c[:, None] + np.array([[r["bias_x"]], [r["bias_y"]]]) + 2 * L @ circ
                ax.fill(-xy[1], xy[0], color=BLUE, alpha=0.25, lw=0)
                ax.plot(-xy[1], xy[0], color=BLUE, lw=1)
                ax.plot(-c[1], c[0], ".", color=INK, ms=3)
        ax.plot(0, 0, "s", color=ORANGE, ms=7)
        ax.annotate("stance foot", (0, 0), (8, -3), textcoords="offset points", color=INK2)
        ax.set_aspect("equal")
        ax.set_title(f"{sim.METHOD_NAMES[m]}: 2σ error ellipses")
        ax.set_xlabel("Lateral position (m), left is negative")
    np.atleast_1d(axes)[0].set_ylabel("Forward position (m)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_by_cause(df, path):
    t = df[(df["head"] == "track") & df["in_view"]]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
    for ax, m in zip(axes, sim.METHODS):
        g = t[t["method"] == m].groupby("range_m").mean(numeric_only=True)
        ax.plot(g.index, 100 * g["rms_pose_only"], color=BLUE, label="joint-angle error only")
        ax.plot(g.index, 100 * g["rms_detector_only"], color=ORANGE, label="detector / depth-sensor error only")
        ax.plot(g.index, 100 * g["rms"], color=INK, lw=1, ls="--", label="both")
        ax.set_yscale("log")
        ax.set_ylim(0.01, 100)
        ax.set_title(sim.METHOD_NAMES[m])
        ax.set_xlabel("Ball range from stance foot (m)")
    axes[0].set_ylabel("RMS foot-frame error (cm, log scale)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default=str(sim.DETECTOR_DIR), help="folder with ball_detection_results.csv")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. 'finetuned'")
    ap.add_argument("--camera", choices=["bitbots", "checkpoint"], default="bitbots",
                    help="bitbots: 672x376, f=362.65 px (repo); checkpoint: 1280x720, f=1200 px")
    a = ap.parse_args()

    out = Path(__file__).resolve().parent / ("results" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(exist_ok=True)
    robot = sim.Robot() if a.camera == "bitbots" else sim.Robot.checkpoint_camera()
    det = sim.DetectorModel(a.detector)

    df = run(robot, det)
    df.to_csv(out / "sweep.csv", index=False)
    json.dump(fit_model(df), open(out / "error_model.json", "w"), indent=2)
    plot_error_vs_range(df, robot, out / "error_vs_range.png")
    plot_ellipses(df, out / "error_ellipses.png")
    plot_by_cause(df, out / "error_by_cause.png")
    plot_vs_literature(df, out / "error_vs_literature.png")
    la = lever_arm_check(robot, det)
    la.to_csv(out / "lever_arm_check.csv", index=False)

    pd.set_option("display.width", 200)
    t = df[(df["head"] == "track")]
    print(f"Detector overall miss rate: {100 * det.overall_miss:.1f}%")
    print("\nTracking head, averaged over bearing (cm):")
    s = t.groupby(["method", "range_m"])[["bias_rad", "std_rad", "std_tan", "rms"]].mean() * 100
    print(s.unstack(0).iloc[[0, 4, 9, 14, 19]].round(2).to_string())
    print("\nLever-arm check, M2 with head-pitch noise only (cm):")
    lp = la.assign(mc_std_cm=100 * la.mc_std_m, analytic_std_cm=100 * la.analytic_std_m, mc_bias_cm=100 * la.mc_bias_m)
    print(lp[["range_m", "mc_std_cm", "analytic_std_cm", "mc_over_analytic", "mc_bias_cm"]].iloc[[0, 4, 9, 14, 16, 19]].round(3).to_string(index=False))
    off = la[(la.mc_over_analytic - 1).abs() > 0.05]
    print("First range where Monte Carlo and the formula differ by more than 5%:",
          f"{off.range_m.iloc[0]:.2f} m" if len(off) else "none up to 4 m")
    print("\nDropout and ball size, tracking head, bearing 0:")
    d0 = t[(t["method"] == "M2") & (t["bearing_deg"] == 0)].set_index("range_m")[["diameter_px", "dropout", "in_view"]]
    print(d0.iloc[[0, 4, 9, 14, 19]].round(2).to_string())
    print("\nFraction of fixed-head poses with the ball outside the image:")
    fx = df[(df["head"] != "track") & (df["method"] == "M2")]
    print((1 - fx.groupby("head")["in_view"].mean()).round(2).to_string())
    print(f"\nSaved to {out}")
