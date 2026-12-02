"""Plot the simulated and one-dimensional reference temperature profiles."""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("--output", default="groundwater-heat.svg")
    args = parser.parse_args()

    data = np.genfromtxt(args.profile, delimiter=",", names=True)
    figure, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    for x, color in zip(np.unique(data["x"]), ("#0072b2", "#d55e00"), strict=True):
        column = data[data["x"] == x]
        ax.plot(column["temperature"], column["y"], color=color, label=f"Underworld3, x={x:g}")
        ax.plot(
            column["reference_1d_temperature"], column["y"], "--", color=color,
            label=f"1D reference, x={x:g}",
        )
    ax.set(xlabel="Temperature (nondimensional)", ylabel="Vertical coordinate y (nondimensional)")
    ax.legend(frameon=False)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
