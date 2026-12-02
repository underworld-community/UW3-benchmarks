"""Plot the heat-flux and velocity time series from blankenbach_model.py."""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics")
    parser.add_argument("--output", default="blankenbach.svg")
    args = parser.parse_args()

    time, surface, base, speed = np.loadtxt(args.metrics, delimiter=",", skiprows=1, unpack=True, ndmin=2)
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 5), layout="constrained")
    axes[0].plot(time, surface, color="#0072b2", label="Top")
    axes[0].plot(time, base, "--", color="#d55e00", label="Bottom")
    axes[0].axhline(4.884409, color="#555555", linestyle=":", label="Published steady state")
    axes[0].set_ylabel("Nusselt number")
    axes[0].legend(frameon=False)
    axes[1].plot(time, speed, color="#0072b2")
    axes[1].axhline(42.864947, color="#555555", linestyle=":")
    axes[1].set(xlabel="Nondimensional time", ylabel="RMS velocity")
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
