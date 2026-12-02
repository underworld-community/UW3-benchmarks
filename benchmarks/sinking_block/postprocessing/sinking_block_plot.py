"""Plot sinking-block center speed from one or more model CSV files."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    parser.add_argument("metrics", type=Path, nargs="+")
    args = parser.parse_args()

    cases = {}
    for source in args.metrics:
        with source.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                cases.setdefault(row["variant"], []).append(row)
    if not cases:
        parser.error("Provide at least one CSV row from the model.")

    figure, axes = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for variant, rows in sorted(cases.items()):
        rows.sort(key=lambda row: float(row["cell_size_m"]))
        mesh_sizes = [float(row["cell_size_m"]) / 1000.0 for row in rows]
        speeds = [abs(float(row["center_velocity_m_s"])) * 1e9 for row in rows]
        reference = abs(float(rows[0]["reference_velocity_m_s"])) * 1e9
        line, = axes.semilogx(mesh_sizes, speeds, marker="o", label=variant)
        axes.axhline(reference, linestyle="--", color=line.get_color(), label=f"{variant} reference")
    axes.set(xlabel="Cell size (km)", ylabel="Center sinking speed (nm/s)")
    axes.legend(frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
