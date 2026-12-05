"""Validate the PIV code against synthetic images with a known answer.

Runs three flows (uniform shift, Lamb-Oseen vortex, potential flow past a cylinder)
through one, two and three correlation passes, measures the error against the exact
field, sweeps the sub-pixel displacement to show peak locking, and writes the figures
to figures/ and a summary table to results/validation_summary.md.

Usage:  python scripts/run_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piv import CylinderFlow, LambOseenVortex, UniformFlow, make_image_pair, piv_multipass  # noqa: E402
from piv.metrics import errors, summary  # noqa: E402

FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

INK = "#13233a"
RED = "#c4302a"
GREY = "#8e9baa"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

CASES = {
    "Uniform shift (3.3, 1.7) px": (UniformFlow(3.3, 1.7), (256, 256)),
    "Lamb-Oseen vortex, 6 px peak": (LambOseenVortex(256, 256, rc=45, peak=6), (512, 512)),
    "Cylinder, potential flow, U = 4 px": (CylinderFlow(200, 256, R=56, U=4), (512, 640)),
}
PASSES = [(64,), (64, 32), (64, 32, 16)]


def run_cases():
    rows = []
    results = {}
    for name, (field, shape) in CASES.items():
        a, b = make_image_pair(field, shape=shape, seed=2)
        for p in PASSES:
            r = piv_multipass(a, b, p, solid=getattr(field, "solid", None))
            s = summary(r, field)
            rows.append((name, " → ".join(f"{w}" for w in p), s))
            results[(name, p)] = (r, a)
    return rows, results


def fig_cylinder(results):
    name = "Cylinder, potential flow, U = 4 px"
    field = CASES[name][0]
    r, a = results[(name, (64, 32, 16))]
    eu, ev = field(r.x, r.y)
    err = np.hypot(r.u - eu, r.v - ev)
    err[r.masked] = np.nan

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.imshow(a, cmap="gray_r", vmin=0, vmax=np.percentile(a, 99.5))
    ax.set_title("Synthetic frame A (particles)", color=INK)
    ax.set_axis_off()

    ax = axes[1]
    mag = np.hypot(r.u, r.v)
    pc = ax.pcolormesh(r.x, r.y, mag, cmap="Blues", shading="auto", vmin=0, vmax=8)
    k = 3
    ax.quiver(r.x[::k, ::k], r.y[::k, ::k], r.u[::k, ::k], -r.v[::k, ::k], color=INK, scale=120, width=0.0022)
    ax.add_patch(plt.Circle((field.cx, field.cy), field.R, fill=False, color=INK, lw=1.5))
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Measured displacement (64 → 32 → 16 px)", color=INK)
    fig.colorbar(pc, ax=ax, shrink=0.8, label="|d| (px)")

    ax = axes[2]
    pe = ax.pcolormesh(r.x, r.y, err, cmap="Reds", shading="auto", vmin=0, vmax=0.5)
    ax.add_patch(plt.Circle((field.cx, field.cy), field.R, fill=False, color=INK, lw=1.5))
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Error against the exact field", color=INK)
    fig.colorbar(pe, ax=ax, shrink=0.8, label="|error| (px)")
    fig.savefig(FIG / "cylinder_validation.png")
    plt.close(fig)


def fig_error_vs_passes(rows):
    fig, ax = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
    names = list(CASES)
    width = 0.26
    colours = [GREY, INK, RED]
    for k, p in enumerate(PASSES):
        label = " → ".join(str(w) for w in p) + " px"
        vals = [next(s["rms_error_px"] for n, pp, s in rows if n == nm and pp == " → ".join(map(str, p))) for nm in names]
        xs = np.arange(len(names)) + (k - 1) * width
        ax.bar(xs, vals, width, color=colours[k], label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(names)), ["Uniform shift", "Lamb-Oseen vortex", "Cylinder"])
    ax.set_ylabel("RMS error (px)")
    ax.set_title("Error against the exact field, by correlation passes", color=INK)
    ax.legend(frameon=False, title="Window sizes")
    fig.savefig(FIG / "error_by_passes.png")
    plt.close(fig)


def peak_locking():
    """Mean error of a uniform shift as its sub-pixel part sweeps 0 to 1 px."""
    fracs = np.linspace(0, 1, 11)
    out = {}
    for d in (1.0, 2.6):
        bias = []
        for f in fracs:
            field = UniformFlow(2 + f, 0.0)
            a, b = make_image_pair(field, shape=(256, 256), diameter=d, noise=0.01, seed=7)
            r = piv_multipass(a, b, (64, 32), validate=False)
            eu, _ = errors(r, field)
            bias.append(eu.mean())
        out[d] = np.array(bias)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.plot(fracs, out[1.0], "o-", color=RED, label="particle image 1.0 px")
    ax.plot(fracs, out[2.6], "s-", color=INK, label="particle image 2.6 px")
    ax.set_xlabel("Sub-pixel part of the true displacement (px)")
    ax.set_ylabel("Mean error (px)")
    ax.set_title("Peak locking: small particle images pull towards whole pixels", color=INK)
    ax.legend(frameon=False)
    fig.savefig(FIG / "peak_locking.png")
    plt.close(fig)
    return fracs, out


def write_summary(rows, fracs, locking):
    lines = [
        "# Validation summary",
        "",
        "Generated by `scripts/run_validation.py`. Synthetic images, fixed random seeds; "
        "errors are measured against the exact displacement field at each window centre. "
        "Windows overlap by 50%.",
        "",
        "| Flow | Windows (px) | Vectors | Replaced (%) | RMS error (px) | 95th percentile (px) | Mean error u, v (px) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, p, s in rows:
        lines.append(
            f"| {name} | {p} | {s['vectors']} | {s['replaced_pct']:.1f} | {s['rms_error_px']:.3f} | "
            f"{s['p95_error_px']:.3f} | {s['bias_u_px']:+.3f}, {s['bias_v_px']:+.3f} |"
        )
    lines += [
        "",
        "## Peak locking (uniform shift, 64 → 32 px, no validation)",
        "",
        "| Sub-pixel part (px) | Mean error, 1.0 px particles | Mean error, 2.6 px particles |",
        "| ---: | ---: | ---: |",
    ]
    for f, e1, e2 in zip(fracs, locking[1.0], locking[2.6]):
        lines.append(f"| {f:.1f} | {e1:+.3f} | {e2:+.3f} |")
    lines.append("")
    (RES / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    rows, results = run_cases()
    for name, p, s in rows:
        print(f"{name:38s} {p:14s} RMS {s['rms_error_px']:.3f} px  replaced {s['replaced_pct']:.1f}%")
    fig_cylinder(results)
    fig_error_vs_passes(rows)
    fracs, locking = peak_locking()
    write_summary(rows, fracs, locking)
    print("Figures written to figures/, summary to results/validation_summary.md")
