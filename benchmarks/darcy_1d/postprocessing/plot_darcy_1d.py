"""Plot the pressure and flux profiles saved by the two-layer Darcy benchmark."""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def plot_profile(profile, output, *, interface=-0.25):
    """Save a comparison from the array returned by the Darcy solver."""
    depth, pressure, exact_pressure, flux, exact_flux = profile.T
    figure, axes = plt.subplots(1, 2, figsize=(7, 4), sharey=True, layout="constrained")
    for ax, simulated, reference, label in (
        (axes[0], pressure, exact_pressure, "Pressure"),
        (axes[1], flux, exact_flux, "Vertical Darcy flux"),
    ):
        ax.plot(reference, depth, color="#252525", linewidth=1.5, label="Analytical")
        ax.plot(simulated, depth, "--", color="#0072b2", linewidth=1.5, label="Underworld3")
        ax.axhline(interface, color="#777777", linewidth=0.7)
        ax.set_xlabel(f"{label} (nondimensional)")
    axes[0].set_ylabel("Vertical coordinate y (nondimensional)")
    axes[0].legend(frameon=False)
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", help="CSV written by darcy_1d.py")
    parser.add_argument("--output", default="darcy-profile.svg")
    parser.add_argument("--interface", type=float, default=-0.25,
                        help="Vertical coordinate of the permeability jump")
    args = parser.parse_args()
    profile = np.loadtxt(args.profile, delimiter=",", skiprows=1, ndmin=2)
    plot_profile(profile, args.output, interface=args.interface)


if __name__ == "__main__":
    main()
