"""Plot velocity and temperature diagnostics of the fixed-boundary annulus."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--output", type=Path, default=Path("annulus-free-slip.svg"))
    args = parser.parse_args()

    history = np.atleast_1d(np.genfromtxt(args.history, delimiter=",", names=True))
    fig, (speed, temperature) = plt.subplots(2, 1, figsize=(6, 5), sharex=True, layout="constrained")
    for column, label in (
        ("bulk_speed_rms", "Bulk"),
        ("outer_radial_speed_rms", "Outer radial"),
        ("outer_tangential_speed_rms", "Outer tangential"),
        ("inner_speed_rms", "Inner wall"),
    ):
        speed.plot(history["time"], history[column], marker=".", label=label)
    speed.set_ylabel("RMS speed")
    speed.legend(frameon=False)
    temperature.plot(history["time"], history["mean_temperature"], marker=".")
    temperature.set(xlabel="Time", ylabel="Mean temperature")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
