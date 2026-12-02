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
# Solve two-layer Darcy flow and compare with the analytical pressure solution
# to reproduce the demo figure and inspect the comparison interactively.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Notebook location
#
# Run from the script directory, the case directory, or the repository root.
# Set `case_name` to your folder name when running a copy from the repository root.

# + tags=["active-ipynb"]
# from pathlib import Path
#
# case_name = 'demo'
# for directory in (Path.cwd(), Path('benchmark_scripts'), Path('benchmarks') / case_name / 'benchmark_scripts'):
#     notebook_path = directory / 'run_darcy.py'
#     if notebook_path.is_file():
#         __file__ = str(notebook_path.resolve())
#         break
# else:
#     raise FileNotFoundError('Open this notebook from the script, case, or repository directory.')
# -

# ## Model and numerical setup

# +
"""Run the Darcy demo from TOML inputs and save an analytical comparison figure."""

import argparse
import math
from pathlib import Path
from runpy import run_path
import tomllib

import numpy as np
import sympy
import underworld3 as uw


CASE = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = CASE / "model_inputs" / "darcy.toml"
DEFAULT_FIGURE = CASE / "output" / "figures" / "darcy_profile.svg"


def read_inputs(path):
    """Read mesh and gravity settings from the case TOML file."""
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    if settings.keys() != {"resolution", "mesh_type", "gravity"}:
        raise ValueError("Set resolution, mesh_type, and gravity in the TOML file.")
    resolution = settings["resolution"]
    if type(resolution) is not int or resolution < 4:
        raise ValueError("resolution must be an integer of at least 4.")
    if settings["mesh_type"] not in ("simplex", "quad"):
        raise ValueError("mesh_type must be 'simplex' or 'quad'.")
    gravity = settings["gravity"]
    if type(gravity) not in (int, float) or not math.isfinite(gravity):
        raise ValueError("gravity must be a finite number.")
    return settings


def solve(resolution, mesh_type, gravity):
    """Return centerline samples of pressure and vertical flux with their references."""
    bottom, top = -1.0, 0.0
    interface, pressure_drop = -0.25, 0.5
    lower_permeability, upper_permeability = 1e-4, 1.0
    domain = {"minCoords": (-1.0, bottom), "maxCoords": (0.0, top), "qdegree": 2}
    if mesh_type == "quad":
        mesh = uw.meshing.StructuredQuadBox(elementRes=(resolution, resolution), **domain)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(cellSize=1 / resolution, regular=False, **domain)

    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
    darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability = sympy.Piecewise(
        (lower_permeability, mesh.X[1] < interface), (upper_permeability, True),
    )
    darcy.constitutive_model.Parameters.s = sympy.Matrix([[0, -gravity]])
    darcy.f = 0.0
    darcy.add_dirichlet_bc(pressure_drop, "Bottom")
    darcy.add_dirichlet_bc(0.0, "Top")
    darcy.tolerance = 1e-8
    darcy.solve()

    reference = uw.analytic.TwoLayerDarcy(
        mesh, k_lower=lower_permeability, k_upper=upper_permeability,
        interface=interface, pressure_drop=pressure_drop, gravity=gravity, bottom=bottom, top=top,
    )
    depth = np.linspace(bottom + 0.01, top - 0.01, 99)
    points = np.column_stack((np.full_like(depth, -0.5), depth))
    pressure_values = np.asarray(uw.function.global_evaluate(pressure.sym[0], points)).reshape(-1)
    velocity_values = np.asarray(uw.function.global_evaluate(velocity.sym[1], points)).reshape(-1)
    exact_pressure = np.asarray(reference.evaluate("solution", points)).reshape(-1)
    exact_flux = np.full_like(depth, float(reference.flux))
    return np.column_stack((depth, pressure_values, exact_pressure, velocity_values, exact_flux))


def run_demo(settings, output):
    """Solve the demo case and pass the profile to the plotter in memory."""
    profile = solve(**settings)
    if uw.mpi.rank == 0:
        plot = run_path(str(CASE / "postprocessing" / "plot_darcy.py"))["plot"]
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
