"""Plot the in-memory Darcy profile supplied by the demo runner."""

import matplotlib.pyplot as plt


def plot(profile, output):
    """Save the pressure and flux comparison to the requested figure path."""
    depth, pressure, exact_pressure, flux, exact_flux = profile.T
    figure, axes = plt.subplots(1, 2, figsize=(7, 4), sharey=True, layout="constrained")
    for ax, simulated, analytical, label in (
        (axes[0], pressure, exact_pressure, "Pressure"),
        (axes[1], flux, exact_flux, "Vertical Darcy flux"),
    ):
        ax.plot(analytical, depth, color="#252525", label="Analytical")
        ax.plot(simulated, depth, "--", color="#0072b2", label="Underworld3")
        ax.axhline(-0.25, color="#777777", linewidth=0.7)
        ax.set_xlabel(f"{label} (nondimensional)")
    axes[0].set_ylabel("Vertical coordinate y (nondimensional)")
    axes[0].legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    plt.close(figure)
