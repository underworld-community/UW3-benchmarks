"""Plot the heat flux and RMS velocity recorded by king_convection.py."""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics")
    parser.add_argument("--output", default="king-convection.svg")
    args = parser.parse_args()

    time, top, bottom, speed = np.loadtxt(args.metrics, delimiter=",", skiprows=1, unpack=True, ndmin=2)
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 5), layout="constrained")
    axes[0].plot(time, top, color="#0072b2", label="Top")
    axes[0].plot(time, bottom, "--", color="#d55e00", label="Bottom")
    axes[0].set_ylabel("Nusselt number")
    axes[0].legend(frameon=False)
    axes[1].plot(time, speed, color="#0072b2")
    axes[1].set(xlabel="Nondimensional time", ylabel="RMS velocity")
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
