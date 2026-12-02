"""Plot a hot-pipe benchmark profile from its CSV results."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--output", type=Path, default=Path("hot-pipe-profile.svg"))
    args = parser.parse_args()

    y, numerical, exact = np.loadtxt(args.profile, delimiter=",", skiprows=1, unpack=True)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.plot(y, numerical, label="Underworld3")
    ax.plot(y, exact, linestyle="--", color="black", label="Analytical")
    ax.set(xlabel="Vertical position", ylabel="Temperature")
    ax.legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
