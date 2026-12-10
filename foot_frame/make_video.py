"""
Animation for the presentation video: the pipeline working as the ball moves away.

Left:  simulated head-camera image with the true ball and the detected circle.
Right: stance-foot frame from above with the true ball, the current ground-plane (M2)
       estimate, and the 2-sigma error ellipse.

    python make_video.py --detector ../detector/results_finetuned --tag finetuned

Writes pipeline.mp4 if ffmpeg is installed, otherwise pipeline.gif.
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle

import sim
from style import plt, BLUE, ORANGE, INK, INK2

METHOD = "M2"
FRAMES = 90
FPS = 10


def build(robot, detector, seed=3):
    rng = np.random.default_rng(seed)
    ranges = np.linspace(0.3, 4.0, FRAMES)
    bearing = 12 * np.sin(np.linspace(0, 2 * np.pi, FRAMES))       # gentle sideways drift, deg
    frames = []
    for rg, b in zip(ranges, bearing):
        o = sim.simulate_pose(robot, detector, rg, b, "track", 2000, rng)
        e = o["err"][METHOD]
        ok = ~o["lost"][METHOD]
        frames.append(dict(range=rg, true=o["true_xy"], px=o["px"], i=0, detected=bool(ok[0]),
                           est=o["true_xy"] + e[0], mean=e[ok].mean(0), cov=np.cov(e[ok].T),
                           rms=np.sqrt((e[ok] ** 2).sum(1).mean()), dropout=1 - ok.mean()))
    return frames


def animate(frames, robot, path):
    fig, (axc, axt) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ang = np.linspace(0, 2 * np.pi, 120)
    circ = np.stack([np.cos(ang), np.sin(ang)])

    # camera panel
    axc.add_patch(Rectangle((0, 0), robot.width, robot.height, facecolor="#eef3ee", edgecolor=INK2, lw=1))
    true_c = Circle((0, 0), 1, facecolor="white", edgecolor=INK, lw=1.2)
    det_c = Circle((0, 0), 1, facecolor="none", edgecolor=ORANGE, lw=2)
    axc.add_patch(true_c)
    axc.add_patch(det_c)
    note = axc.text(robot.width / 2, robot.height - 14, "", ha="center", color=INK2)
    axc.set_xlim(-10, robot.width + 10)
    axc.set_ylim(robot.height + 10, -10)
    axc.set_aspect("equal")
    axc.grid(False)
    axc.set_xlabel("Image column (px)")
    axc.set_ylabel("Image row (px)")

    # top-down panel
    axt.plot(0, 0, "s", color=INK2, ms=8)
    axt.annotate("stance foot", (0, 0), (8, -4), textcoords="offset points", color=INK2)
    ell_fill, = axt.fill([], [], color=BLUE, alpha=0.22, lw=0)
    ell_line, = axt.plot([], [], color=BLUE, lw=1.5, label="2σ error ellipse")
    true_p, = axt.plot([], [], "o", color=INK, ms=6, label="true ball")
    est_p, = axt.plot([], [], "x", color=ORANGE, ms=9, mew=2.5, label="estimate")
    axt.set_xlim(-2.0, 2.0)
    axt.set_ylim(-0.3, 5.2)
    axt.set_aspect("equal")
    axt.set_xlabel("Lateral position (m)")
    axt.set_ylabel("Forward position (m)")
    axt.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    def draw(k):
        f = frames[k]
        px = f["px"]
        true_c.set_center((px["u0"], px["v0"]))
        true_c.set_radius(px["r0"])
        det_c.set_visible(f["detected"])
        det_c.set_center((px["u"][0], px["v"][0]))
        det_c.set_radius(px["r"][0])
        note.set_text("" if f["detected"] else "ball not detected")
        axc.set_title(f"Simulated head camera: ball {2 * px['r0']:.0f} px wide")
        L = np.linalg.cholesky(f["cov"])
        el = (f["true"] + f["mean"])[:, None] + 2 * L @ circ
        ell_fill.set_xy(np.column_stack([-el[1], el[0]]))
        ell_line.set_data(-el[1], el[0])
        true_p.set_data([-f["true"][1]], [f["true"][0]])
        est_p.set_data([-f["est"][1]] if f["detected"] else [], [f["est"][0]] if f["detected"] else [])
        axt.set_title(f"Foot frame: range {f['range']:.1f} m, RMS error {100 * f['rms']:.1f} cm")
        return ()

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / FPS)
    if animation.writers.is_available("ffmpeg"):
        out = path.with_suffix(".mp4")
        anim.save(out, writer="ffmpeg", fps=FPS, dpi=160)
    else:
        out = path.with_suffix(".gif")
        anim.save(out, writer="pillow", fps=FPS, dpi=110)
    draw(len(frames) // 3)
    fig.savefig(path.with_name(path.stem + "_frame.png"), dpi=160)
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default=str(sim.DETECTOR_DIR))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(__file__).resolve().parent / ("results" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(exist_ok=True)
    robot = sim.Robot()
    print("Saved", animate(build(robot, sim.DetectorModel(a.detector)), robot, out / "pipeline"))
