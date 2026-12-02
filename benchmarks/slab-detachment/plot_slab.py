"""Plot the measured neck width of the sinking slab."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="A metrics CSV written by slab_model.py")
    parser.add_argument("--output", type=Path, default=Path("slab-neck.svg"))
    args = parser.parse_args()

    rows = np.genfromtxt(args.metrics, delimiter=",", names=True, ndmin=1)
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(rows["time_myr"], rows["neck_width_km"], marker="o", label="Underworld3")
    ax.axhline(80, color="0.4", linestyle="--", linewidth=0.9, label="Initial geometry")
    ax.set(xlabel="Time (Myr)", ylabel="Neck width (km)")
    ax.legend(frameon=False)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
