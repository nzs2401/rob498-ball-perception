"""
Where do kicks fail, and why?

For every head mode and range band, each simulated kick ends in exactly one of
    out of view      ball centre outside the image (head cannot or does not look at it)
    detector dropout ball in view but not detected
    missed contact   detected, but the foot-frame error is outside the contact zone
    success
Missed contact is then attributed by ablation: the miss rate with joint-angle
noise only, and with detector / depth-sensor noise only.

    python failure_causes.py --detector ../detector/results_finetuned --tag finetuned

Outputs (results[_tag]/): failure_causes.csv, failure_causes_M2.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sim
from style import plt, BLUE, ORANGE, AQUA, YELLOW, INK2
from tolerance import TOL_X, ZONES
from foot_frame_sweep import RANGES, BEARINGS, HEADS

BANDS = [("near, under 0.6 m", 0.0, 0.6), ("mid, 0.6 to 2 m", 0.6, 2.0), ("far, over 2 m", 2.0, 9.0)]
N = 3000


def miss(e, tol_y):
    return ~((np.abs(e[:, 0]) <= TOL_X) & (np.abs(e[:, 1]) <= tol_y))


def run(robot, detector, zone="solid", seed=11):
    rng = np.random.default_rng(seed)
    tol_y = ZONES[zone]
    rows = []
    for rg in RANGES:
        band = next(b[0] for b in BANDS if b[1] <= rg < b[2])
        for b in BEARINGS:
            for head in HEADS:
                o = sim.simulate_pose(robot, detector, rg, b, head, N, rng)
                abl = {k: sim.simulate_pose(robot, detector, rg, b, head, N, rng, noise=k, dropout=False)
                       for k in ("pose", "detector")}
                for m in sim.METHODS:
                    row = dict(method=m, head=str(head), band=band, range_m=rg, bearing_deg=b,
                               diameter_px=o["diameter_px"], clipped=float(o["clipped"]))
                    if not o["in_view"]:
                        row.update(out_of_view=1.0, dropout=0.0, missed_contact=0.0, success=0.0)
                    else:
                        seen = ~o["lost"][m]
                        mc = np.zeros(N, bool)
                        mc[seen] = miss(o["err"][m][seen], tol_y)
                        row.update(out_of_view=0.0, dropout=float((~seen).mean()),
                                   missed_contact=float(mc.mean()), success=float((seen & ~mc).mean()))
                        for k, a in abl.items():
                            ok = ~a["lost"][m]
                            row[f"miss_{k}_noise_only"] = float(miss(a["err"][m][ok], tol_y).mean())
                    rows.append(row)
    df = pd.DataFrame(rows)
    keys = ["method", "head", "band"]
    return df.groupby(keys, sort=False).mean(numeric_only=True).drop(columns=["range_m", "bearing_deg"]).reset_index()


def plot(t, path, zone, m="M2"):
    g = t[t["method"] == m]
    heads = [str(h) for h in HEADS]
    names = {"track": "Head tracks ball", "0": "Head pitch 0°", "15": "Head pitch 15°", "30": "Head pitch 30°"}
    cols = [("success", BLUE, "foot contacts ball"), ("missed_contact", ORANGE, "missed contact"),
            ("dropout", AQUA, "detector dropout"), ("out_of_view", YELLOW, "ball out of view")]
    fig, axes = plt.subplots(1, len(heads), figsize=(11, 2.6), sharey=True)
    for ax, h in zip(axes, heads):
        d = g[g["head"] == h].set_index("band").loc[[b[0] for b in BANDS][::-1]]
        left = np.zeros(len(d))
        for c, color, lab in cols:
            v = 100 * d[c].to_numpy()
            ax.barh(d.index, v, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.62, label=lab)
            for y, (x0, w) in enumerate(zip(left, v)):
                if w >= 9:
                    ax.text(x0 + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=8,
                            color="#0b0b0b" if color == YELLOW else "white")
            left += v
        ax.set_xlim(0, 100)
        ax.set_title(names[h])
        ax.set_xlabel("Share of kicks (%)")
        ax.grid(axis="y", visible=False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"{sim.METHOD_NAMES[m]}: kick outcome by ball range, {zone} contact zone",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default=str(sim.DETECTOR_DIR))
    ap.add_argument("--tag", default="")
    ap.add_argument("--zone", choices=list(ZONES), default="solid")
    a = ap.parse_args()
    out = Path(__file__).resolve().parent / ("results" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(exist_ok=True)

    t = run(sim.Robot(), sim.DetectorModel(a.detector), a.zone)
    t.to_csv(out / "failure_causes.csv", index=False)
    plot(t, out / "failure_causes_M2.png", a.zone)

    pd.set_option("display.width", 220)
    s = t[["out_of_view", "dropout", "missed_contact", "success"]].sum(axis=1)
    assert np.allclose(s, 1.0), "outcome fractions must sum to 1"
    print("M2 (fractions of all kicks; miss_* are conditional on a detection):")
    print(t[t["method"] == "M2"].drop(columns="method").round(3).to_string(index=False))
    print(f"\nSaved to {out}")
