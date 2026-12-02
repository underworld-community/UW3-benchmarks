"""Plot mantle-convection diagnostics from the benchmark CSV."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--output", type=Path, default=Path("bunge-annulus-history.svg"))
    args = parser.parse_args()

    history = np.atleast_1d(np.genfromtxt(args.history, delimiter=",", names=True))
    fig, axes = plt.subplots(3, 1, figsize=(6, 6), sharex=True, layout="constrained")
    for ax, column, label in zip(
        axes,
        ("rms_velocity_cm_per_year", "mean_temperature_kelvin", "upper_nusselt"),
        ("RMS speed (cm/yr)", "Mean temperature (K)", "Top Nusselt number"),
    ):
        ax.plot(history["time_myr"], history[column], marker=".", markersize=4)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Time (Myr)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
