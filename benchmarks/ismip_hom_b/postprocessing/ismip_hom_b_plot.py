"""Plot the ISMIP-HOM B diagnostics from a saved profile."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()

    with args.profile.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("Provide at least one profile row from the model.")
    x = [float(row["x_fraction"]) for row in rows]
    figure, (surface, basal) = plt.subplots(2, 1, figsize=(5.5, 5), sharex=True, layout="constrained")
    surface.plot(x, [float(row["surface_velocity_m_per_year"]) for row in rows], label="Underworld3")
    basal.plot(x, [float(row["basal_shear_pa"]) / 1000 for row in rows], label="Underworld3")
    if "surface_reference_m_per_year" in rows[0]:
        surface.plot(
            x, [float(row["surface_reference_m_per_year"]) for row in rows],
            "--", label="Analytical",
        )
        basal.plot(
            x, [float(row["basal_reference_pa"]) / 1000 for row in rows],
            "--", label="Analytical",
        )
        surface.legend(frameon=False)
        for axes, center in (
            (surface, float(rows[0]["surface_reference_m_per_year"])),
            (basal, float(rows[0]["basal_reference_pa"]) / 1000),
        ):
            # Avoid magnifying round-off in the spatially constant flat solution.
            low, high = axes.get_ylim()
            axes.set_ylim(min(low, center * 0.99), max(high, center * 1.01))
            axes.ticklabel_format(axis="y", style="plain", useOffset=False)
    surface.set_ylabel("Surface speed (m/year)")
    basal.set(xlabel="Distance / wavelength", ylabel="Basal shear stress (kPa)")
    for axes in (surface, basal):
        axes.spines[["top", "right"]].set_visible(False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
