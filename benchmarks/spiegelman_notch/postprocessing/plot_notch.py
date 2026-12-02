"""Plot the pressure and strain-rate profile at the center of the notch."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="A profile CSV written by notch_model.py")
    parser.add_argument("--output", type=Path, default=Path("notch-profile.svg"))
    args = parser.parse_args()

    depth, strain_rate, pressure = np.loadtxt(args.profile, delimiter=",", skiprows=1, unpack=True)
    fig, (strain_ax, pressure_ax) = plt.subplots(1, 2, sharey=True, layout="constrained")
    strain_ax.plot(strain_rate, depth)
    strain_ax.set(xlabel="Strain-rate invariant (s⁻¹)", ylabel="Depth (km)")
    strain_ax.invert_yaxis()
    pressure_ax.plot(pressure, depth, label="Underworld3")
    pressure_ax.plot(depth * 2700 * 9.81 / 1_000, depth, "--", label="Hydrostatic reference")
    pressure_ax.set_xlabel("Pressure (MPa)")
    pressure_ax.legend(frameon=False)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
