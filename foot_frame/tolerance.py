"""
Tolerance analysis: does the SHAPE of the error matter at equal SIZE?

N1  isotropic zero-mean Gaussian (the simple noise used in the kicking papers)
N2  the measured foot-frame error from the simulation: biased, anisotropic,
    non-Gaussian, with detector dropout

Both are scaled to the same overall size  S = sqrt(E[|e|^2])  (RMS, bias included),
and S is swept. A kick counts as a contact if the true ball lies inside the
contact zone centred on where the robot believes the ball is, i.e. if the
error is inside the zone.

    python tolerance.py
    python tolerance.py --detector ../detector/results_finetuned --tag finetuned

Outputs (results[_tag]/):
    tolerance_<zone>.csv, tolerance_<zone>_M2.png, tolerance_<zone>_all_methods.png
    error_shape_M2.png             measured error cloud vs equal-size isotropic noise
    forward_tolerance_sweep.{csv,png}   sensitivity to the assumed forward tolerance
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sim
from style import plt, BLUE, ORANGE, INK, INK2

# Contact zone (m). Foot width from the Pi Plus URDF sole corners (y = +-0.035).
FOOT_WIDTH = 0.07
BALL_RADIUS = 0.0765
TOL_X = 0.05                                   # forward: ASSUMPTION, swing still reaches the ball
ZONES = {                                      # lateral half-width
    "solid": FOOT_WIDTH / 2,                   # ball centre in front of the foot
    "graze": FOOT_WIDTH / 2 + BALL_RADIUS,     # foot touches the ball at all
}
TOL_Y = ZONES["solid"]

KICK_RANGES = [0.3, 1.0, 2.0]                  # range at which the kick target is fixed
SIZES = np.linspace(0.005, 0.20, 40)           # overall error size S (m)
N = 200_000


def contact(e, tol_x=None, tol_y=None):
    tol_x = TOL_X if tol_x is None else tol_x
    tol_y = TOL_Y if tol_y is None else tol_y
    return ((np.abs(e[:, 0]) <= tol_x) & (np.abs(e[:, 1]) <= tol_y)).mean()


def draw_samples(robot, detector, seed=7):
    """Measured foot-frame error clouds: {(method, range): (errors (n,2), dropout)}."""
    rng = np.random.default_rng(seed)
    out = {}
    for rg in KICK_RANGES:
        o = sim.simulate_pose(robot, detector, rg, 0.0, "track", N, rng)
        for m in sim.METHODS:
            out[m, rg] = (o["err"][m][~o["lost"][m]], o["lost"][m].mean())
    return out


def run(samples, seed=8):
    rng = np.random.default_rng(seed)
    iso = rng.normal(size=(N, 2)) / np.sqrt(2)             # unit-RMS isotropic Gaussian
    rows = []
    for m in sim.METHODS:
        for rg in KICK_RANGES:
            e, p_drop = samples[m, rg]
            size0 = np.sqrt((e**2).sum(1).mean())
            bias = np.linalg.norm(e.mean(0))
            ev = np.sqrt(np.linalg.eigvalsh(np.cov(e.T)))
            for S in SIZES:
                n1, n2 = contact(iso * S), contact(e * (S / size0))
                rows.append(dict(method=m, range_m=rg, size_m=S, measured_size_m=size0,
                                 dropout=p_drop, bias_over_size=bias / size0,
                                 axis_ratio=ev[1] / ev[0],
                                 N1=n1, N2=n2, N2_with_dropout=n2 * (1 - p_drop)))
    return pd.DataFrame(rows)


def panel(ax, g, legend=False):
    x = 100 * g["size_m"]
    ax.plot(x, 100 * g["N1"], color=BLUE, label="N1 isotropic Gaussian")
    ax.plot(x, 100 * g["N2"], color=ORANGE, label="N2 measured shape")
    ax.plot(x, 100 * g["N2_with_dropout"], color=ORANGE, lw=1.2, ls="--",
            label="N2 with detector dropout")
    s0 = 100 * g["measured_size_m"].iloc[0]
    if s0 <= x.max():
        ax.axvline(s0, color=INK2, lw=0.8, ls=":")
        ax.annotate("measured\nsize", (s0, 4), (3, 0), textcoords="offset points",
                    color=INK2, fontsize=7, va="bottom")
    ax.set_ylim(0, 103)
    ax.set_xlim(0, x.max())


def plot(df, path, methods):
    fig, axes = plt.subplots(len(methods), len(KICK_RANGES), sharex=True, sharey=True, squeeze=False,
                             figsize=(3.4 * len(KICK_RANGES), 2.5 * len(methods) + 0.5))
    for i, m in enumerate(methods):
        for j, rg in enumerate(KICK_RANGES):
            ax = axes[i, j]
            panel(ax, df[(df["method"] == m) & (df["range_m"] == rg)])
            ax.set_title(f"{sim.METHOD_NAMES[m]}, ball at {rg:g} m")
            if i == len(methods) - 1:
                ax.set_xlabel("Overall error size, RMS (cm)")
        axes[i, 0].set_ylabel("Foot contacts ball (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06 if len(methods) == 1 else -0.02))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_shape(samples, path, m="M2"):
    """Measured error cloud next to an isotropic Gaussian of the same RMS size."""
    fig, axes = plt.subplots(1, len(KICK_RANGES), figsize=(3.6 * len(KICK_RANGES), 3.9))
    ang = np.linspace(0, 2 * np.pi, 200)
    circ = np.stack([np.cos(ang), np.sin(ang)])
    for ax, rg in zip(axes, KICK_RANGES):
        e, _ = samples[m, rg]
        S = np.sqrt((e**2).sum(1).mean())
        sub = e[:: max(1, len(e) // 1500)] * 100
        ax.scatter(-sub[:, 1], sub[:, 0], s=3, color=ORANGE, alpha=0.25, lw=0)
        L = np.linalg.cholesky(np.cov(e.T))
        el = (e.mean(0)[:, None] + 2 * L @ circ) * 100
        ax.plot(-el[1], el[0], color=ORANGE, label="N2 measured, 2σ")
        ax.plot(2 * S / np.sqrt(2) * 100 * circ[0], 2 * S / np.sqrt(2) * 100 * circ[1], color=BLUE,
                label="N1 isotropic, 2σ, same RMS")
        for name, ls in (("solid", "-"), ("graze", "--")):
            w, h = ZONES[name] * 100, TOL_X * 100
            ax.plot([-w, w, w, -w, -w], [-h, -h, h, h, -h], color=INK, lw=1, ls=ls,
                    label=f"contact zone ({name})")
        lim = max(12, 2.6 * S * 100)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"Ball at {rg:g} m (RMS {100 * S:.1f} cm)")
        ax.set_xlabel("Lateral error (cm)")
    axes[0].set_ylabel("Forward error (cm)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"{sim.METHOD_NAMES[m]}: measured foot-frame error vs equal-size isotropic noise",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def forward_sweep(samples, out, m="M2", ranges=(1.0, 2.0), seed=9):
    """Contact rate at the MEASURED error size as the assumed forward tolerance varies."""
    rng = np.random.default_rng(seed)
    iso = rng.normal(size=(N, 2)) / np.sqrt(2)
    tols = np.linspace(0.01, 0.15, 29)
    rows = []
    for rg in ranges:
        e, _ = samples[m, rg]
        S = np.sqrt((e**2).sum(1).mean())
        for zone, ty in ZONES.items():
            for tx in tols:
                rows.append(dict(method=m, range_m=rg, zone=zone, tol_x_m=tx,
                                 N1=contact(iso * S, tx, ty), N2=contact(e, tx, ty)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "forward_tolerance_sweep.csv", index=False)
    fig, axes = plt.subplots(len(ZONES), len(ranges), figsize=(3.6 * len(ranges), 2.6 * len(ZONES) + 0.4),
                             sharex=True, sharey=True, squeeze=False)
    for i, zone in enumerate(ZONES):
        for j, rg in enumerate(ranges):
            g = df[(df["zone"] == zone) & (df["range_m"] == rg)]
            ax = axes[i, j]
            ax.plot(100 * g["tol_x_m"], 100 * g["N1"], color=BLUE, label="N1 isotropic Gaussian")
            ax.plot(100 * g["tol_x_m"], 100 * g["N2"], color=ORANGE, label="N2 measured shape")
            ax.axvline(100 * TOL_X, color=INK2, lw=0.8, ls=":")
            ax.set_ylim(0, 103)
            ax.set_title(f"{zone} zone (±{100 * ZONES[zone]:.1f} cm lateral), ball at {rg:g} m", fontsize=9)
            if i == len(ZONES) - 1:
                ax.set_xlabel("Forward tolerance (± cm)")
        axes[i, 0].set_ylabel("Foot contacts ball (%)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    fig.savefig(out / "forward_tolerance_sweep.png")
    plt.close(fig)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default=str(sim.DETECTOR_DIR))
    ap.add_argument("--tag", default="")
    ap.add_argument("--camera", choices=["bitbots", "checkpoint"], default="bitbots")
    ap.add_argument("--zone", choices=list(ZONES), default="solid")
    a = ap.parse_args()
    TOL_Y = ZONES[a.zone]
    out = Path(__file__).resolve().parent / ("results" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(exist_ok=True)

    robot = sim.Robot() if a.camera == "bitbots" else sim.Robot.checkpoint_camera()
    samples = draw_samples(robot, sim.DetectorModel(a.detector))
    df = run(samples)
    plot_shape(samples, out / "error_shape_M2.png")
    fs = forward_sweep(samples, out)
    df.to_csv(out / f"tolerance_{a.zone}.csv", index=False)
    plot(df, out / f"tolerance_{a.zone}_M2.png", ["M2"])
    plot(df, out / f"tolerance_{a.zone}_all_methods.png", sim.METHODS)

    print(f"Contact zone: +-{100*TOL_X:.1f} cm forward, +-{100*TOL_Y:.1f} cm lateral\n")
    print("Shape of the measured error, and contact rate at the measured size:")
    rows = []
    for (m, rg), g in df.groupby(["method", "range_m"]):
        k = (g["size_m"] - g["measured_size_m"]).abs().idxmin()
        gap = (g["N2"] - g["N1"])
        rows.append(dict(method=m, range_m=rg, size_cm=100 * g["measured_size_m"].iloc[0],
                         axis_ratio=g["axis_ratio"].iloc[0], bias_over_size=g["bias_over_size"].iloc[0],
                         dropout=g["dropout"].iloc[0], N1_at_size=g.loc[k, "N1"], N2_at_size=g.loc[k, "N2"],
                         max_gap_N2_minus_N1=gap.loc[gap.abs().idxmax()]))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    fs["gap"] = fs["N2"] - fs["N1"]
    print("\nM2, N2 minus N1 at the measured size, by forward tolerance (percentage points):")
    piv = fs[np.isin(np.round(fs["tol_x_m"], 3), [0.02, 0.05, 0.10, 0.15])]
    print((100 * piv.pivot_table(index=["zone", "range_m"], columns="tol_x_m", values="gap")).round(1).to_string())
    print(f"\nSaved to {out}")
