"""Plot the numerical and pure-rotation temperature fields from CSV results."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("rotating-cone.svg"))
    args = parser.parse_args()

    x, y, numerical, reference = np.loadtxt(args.results, delimiter=",", skiprows=1, unpack=True)
    shape = (np.unique(y).size, np.unique(x).size)
    x, y, numerical, reference = [field.reshape(shape) for field in (x, y, numerical, reference)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), sharex=True, sharey=True, layout="constrained")
    levels = np.linspace(0, 1, 21)
    for ax, field, title in zip(axes[:2], (numerical, reference), ("Underworld3", "Rigid rotation")):
        temperature = ax.contourf(x, y, field, levels=levels, cmap="cividis", extend="both")
        ax.set_title(title)
    error = numerical - reference
    extent = max(np.max(np.abs(error)), 1.0e-8)
    difference = axes[2].contourf(x, y, error, levels=np.linspace(-extent, extent, 21), cmap="RdBu_r")
    axes[2].set_title("Difference")
    for ax in axes:
        ax.set(xlabel="x", aspect="equal")
    axes[0].set_ylabel("y")
    fig.colorbar(temperature, ax=axes[:2], label="Temperature", orientation="horizontal")
    fig.colorbar(difference, ax=axes[2], label="Temperature error", orientation="horizontal")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
