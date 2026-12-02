# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Darcy flow benchmark demo
#
# Use the shared two-layer Darcy model and its analytical pressure solution
# to reproduce the demo figure and inspect the comparison interactively.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Notebook location
#
# Run from the script directory or the repository root.

# + tags=["active-ipynb"]
# from pathlib import Path
#
# notebook_path = Path.cwd() / 'run_darcy.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'demo/benchmark_scripts/run_darcy.py'
# notebook_path = notebook_path.resolve(strict=True)
# __file__ = str(notebook_path)
# -

# ## Model and numerical setup

# +
"""Run the Darcy demo from TOML inputs and save an analytical comparison figure."""

import argparse
from pathlib import Path
from runpy import run_path

import underworld3 as uw


DEMO = Path(__file__).resolve().parents[1]
CASE = DEMO.parent / "benchmarks" / "darcy_1d" / "benchmark_scripts"
DEFAULT_INPUTS = DEMO / "model_inputs" / "darcy.toml"
DEFAULT_FIGURE = DEMO / "output" / "figures" / "darcy_profile.svg"


_MODEL = run_path(str(CASE / "darcy_1d.py"))
read_inputs = _MODEL["read_inputs"]


def run_demo(settings, output):
    """Solve with the shared benchmark and pass the profile to plotting in memory."""
    profile = _MODEL["solve"](**settings)
    if uw.mpi.rank == 0:
        plot = run_path(str(DEMO / "postprocessing" / "plot_darcy.py"))["plot"]
        plot(profile, output)
    return profile
# -

# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# + tags=["active-ipynb"]
# settings = read_inputs(DEFAULT_INPUTS)
# figure = DEFAULT_FIGURE
# -

# ## Run and inspect the benchmark

# + tags=["active-ipynb"]
# profile = run_demo(settings, figure)
# print(f'Maximum pressure error: {max(abs(profile[:, 1] - profile[:, 2])):.6g}')
# -

# ## Comparison figure

# + tags=["active-ipynb"]
# from IPython.display import SVG, display
#
# display(SVG(filename=str(figure)))
# -

# ## Command-line entry point

# +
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
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
