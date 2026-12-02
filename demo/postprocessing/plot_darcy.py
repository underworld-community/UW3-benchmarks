"""Plot the in-memory Darcy profile supplied by the demo runner."""

from pathlib import Path
from runpy import run_path


def plot(profile, output):
    """Save the pressure and flux comparison to the requested figure path."""
    case = Path(__file__).resolve().parents[2] / "benchmarks" / "darcy_1d" / "postprocessing"
    plot_profile = run_path(str(case / "plot_darcy_1d.py"))["plot_profile"]
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_profile(profile, output)
