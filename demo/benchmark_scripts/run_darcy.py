"""Run the Darcy demo from TOML inputs and save an analytical comparison figure."""

import argparse
import math
from pathlib import Path
from runpy import run_path
import tomllib

import underworld3 as uw


DEMO = Path(__file__).resolve().parents[1]
CASE = DEMO.parent / "benchmarks" / "darcy-1d"
DEFAULT_INPUTS = DEMO / "model-inputs" / "darcy.toml"
DEFAULT_FIGURE = DEMO / "output" / "figures" / "darcy-profile.svg"


def read_inputs(path):
    """Read the three editable model settings."""
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    if settings.keys() != {"resolution", "mesh_type", "gravity"}:
        raise ValueError("Set resolution, mesh_type, and gravity in the TOML file.")
    resolution, mesh_type, gravity = (settings[key] for key in ("resolution", "mesh_type", "gravity"))
    if type(resolution) is not int or resolution < 4:
        raise ValueError("resolution must be an integer of at least 4.")
    if mesh_type not in ("simplex", "quad"):
        raise ValueError("mesh_type must be 'simplex' or 'quad'.")
    if type(gravity) not in (int, float) or not math.isfinite(gravity):
        raise ValueError("gravity must be a finite number.")
    return settings


def run_demo(settings, output):
    """Solve with the shared benchmark and pass the profile to plotting in memory."""
    solve = run_path(str(CASE / "darcy_1d.py"))["solve"]
    profile = solve(**settings)
    if uw.mpi.rank == 0:
        plot = run_path(str(DEMO / "postprocessing" / "plot_darcy.py"))["plot"]
        plot(profile, output)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURE)
    args = parser.parse_args()
    try:
        settings = read_inputs(args.inputs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    run_demo(settings, args.output)
    if uw.mpi.rank == 0:
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
