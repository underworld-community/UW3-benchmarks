"""Plot the tracer trajectory and measured sinking velocity."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()

    with args.metrics.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("Provide at least one CSV row from the model.")

    time = [float(row["time"]) for row in rows]
    height = [float(row["y"]) for row in rows]
    figure, (trajectory, velocity) = plt.subplots(2, 1, figsize=(5, 5), layout="constrained")
    trajectory.plot(
        [*time, float(rows[-1]["time_after"])],
        [*height, float(rows[-1]["y_after"])], "o-",
    )
    trajectory.set(ylabel="Tracer height (dimensionless)", xlabel="Time (dimensionless)")
    velocity.plot(time, [float(row["uy"]) for row in rows], "o-", label="Underworld3")
    if rows[0]["uy_reference"]:
        velocity.plot(
            time[0], float(rows[0]["uy_reference"]), marker="x", label="Fourier reference",
        )
        velocity.legend(frameon=False)
    velocity.set(ylabel="Vertical velocity (dimensionless)", xlabel="Time (dimensionless)")
    for axes in (trajectory, velocity):
        axes.spines[["top", "right"]].set_visible(False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
