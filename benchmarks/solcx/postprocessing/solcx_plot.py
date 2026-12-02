"""Plot SolCx refinement errors from the model's CSV output."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_errors(rows, output: Path) -> None:
    """Plot the refinement metrics directly from the solver or a saved table."""
    rows = sorted(rows, key=lambda row: float(row["cell_size"]))
    cell_sizes = [float(row["cell_size"]) for row in rows]
    figure, axes = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for field, marker in (("velocity", "o"), ("pressure", "s")):
        errors = [float(row[f"{field}_relative_l2"]) for row in rows]
        axes.loglog(cell_sizes, errors, marker=marker, label=field.title())
    axes.set(xlabel="Cell size (dimensionless)", ylabel="Relative L₂ error")
    axes.legend(frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with args.metrics.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len({row["cell_size"] for row in rows}) < 2:
        parser.error("Provide results at two or more mesh resolutions.")
    plot_errors(rows, args.figure)


if __name__ == "__main__":
    main()
