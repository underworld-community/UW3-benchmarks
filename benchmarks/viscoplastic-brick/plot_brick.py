"""Plot a strain-rate transect or a completed compression sweep."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="A profile or metrics CSV written by brick_model.py")
    parser.add_argument("--profile", action="store_true", help="Plot strain-rate transects")
    parser.add_argument("--output", type=Path, default=Path("brick-plot.svg"))
    args = parser.parse_args()

    fig, ax = plt.subplots(layout="constrained")
    if args.profile:
        x, lower, upper = np.loadtxt(args.data, delimiter=",", skiprows=1, unpack=True)
        ax.plot(x, lower, label="1 km above bottom")
        ax.plot(x, upper, "--", label="1.5 km above bottom")
        ax.set(xlabel="Horizontal position (km)", ylabel="Strain-rate invariant (s⁻¹)")
    else:
        rows = np.genfromtxt(args.data, delimiter=",", names=True, ndmin=1)
        angles = np.linspace(0, 30)
        ax.plot(angles, 45 - angles / 2, "k-", linewidth=0.9, label="Coulomb")
        ax.plot(angles, 45 - angles / 4, "k--", linewidth=0.9, label="Arthur")
        ax.plot(angles, np.full_like(angles, 45), "k:", linewidth=0.9, label="Roscoe")
        ax.plot(rows["friction_degrees"], rows["left_angle_degrees"], "o", label="Underworld3, left")
        ax.plot(rows["friction_degrees"], rows["right_angle_degrees"], "x", label="Underworld3, right")
        ax.set(xlabel="Input friction angle (°)", ylabel="Shear-band angle above horizontal (°)")
    ax.legend(frameon=False)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
