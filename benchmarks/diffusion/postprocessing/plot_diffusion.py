"""Plot the centerline temperature profile from diffusion_model.py."""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("--output", default="diffusion-profile.svg")
    args = parser.parse_args()

    depth, temperature, reference = np.loadtxt(
        args.profile, delimiter=",", skiprows=1, unpack=True
    )
    figure, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.plot(reference, depth, color="#252525", label="Analytical")
    ax.plot(temperature, depth, "--", color="#0072b2", label="Underworld3")
    ax.set(xlabel="Temperature (nondimensional)", ylabel="Vertical coordinate y (nondimensional)")
    ax.legend(frameon=False)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
