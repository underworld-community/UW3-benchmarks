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

# ## Choose the benchmark inputs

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
BOTTOM, TOP = -1.0, 0.0
INTERFACE, PRESSURE_DROP = -0.25, 0.5
K_LOWER, K_UPPER = 1e-4, 1.0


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
# -

# Edit the mesh resolution, mesh type, or gravity in the TOML file to try another run.

# + tags=["active-ipynb"]
# settings = read_inputs(DEFAULT_INPUTS)
# figure = DEFAULT_FIGURE
# -

# ## Set up the mesh and mesh variables
#
# Use a quadratic pressure field and a linear velocity field on a unit square.

# +
def setup_mesh(resolution, mesh_type):
    domain = {"minCoords": (-1.0, BOTTOM), "maxCoords": (0.0, TOP), "qdegree": 2}
    if mesh_type == "quad":
        mesh = uw.meshing.StructuredQuadBox(elementRes=(resolution, resolution), **domain)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(cellSize=1 / resolution, regular=False, **domain)

    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
    return mesh, pressure, velocity
# -

# + tags=["active-ipynb"]
# mesh, pressure, velocity = setup_mesh(settings["resolution"], settings["mesh_type"])
# mesh
# -

# ## Set the hydraulic conductivity
#
# The lower layer is four orders of magnitude less permeable than the upper layer.

# +
def set_permeability(mesh):
    return sympy.Piecewise((K_LOWER, mesh.X[1] < INTERFACE), (K_UPPER, True))
# -

# + tags=["active-ipynb"]
# permeability = set_permeability(mesh)
# permeability
# -

# ## Configure the Darcy equation and boundary conditions
#
# Apply a pressure drop across the horizontal boundaries. The sides have zero normal flux.

# +
def setup_darcy(mesh, pressure, velocity, permeability, gravity):
    darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability = permeability
    darcy.constitutive_model.Parameters.s = sympy.Matrix([[0, -gravity]])
    darcy.f = 0.0
    darcy.add_dirichlet_bc(PRESSURE_DROP, "Bottom")
    darcy.add_dirichlet_bc(0.0, "Top")
    darcy.tolerance = 1e-8
    return darcy
# -

# + tags=["active-ipynb"]
# darcy = setup_darcy(mesh, pressure, velocity, permeability, settings["gravity"])
# -

# ## Solve

# + tags=["active-ipynb"]
# darcy.solve()
# -

# ## Obtain the analytical solution
#
# Pressure and vertical flux are continuous across the layer interface.

# +
def analytical_reference(mesh, gravity):
    return uw.analytic.TwoLayerDarcy(
        mesh, k_lower=K_LOWER, k_upper=K_UPPER, interface=INTERFACE,
        pressure_drop=PRESSURE_DROP, gravity=gravity, bottom=BOTTOM, top=TOP,
    )
# -

# + tags=["active-ipynb"]
# reference = analytical_reference(mesh, settings["gravity"])
# -

# ## Compare pressure and vertical flux
#
# Sample both solutions on the vertical centerline.

# +
def sample_profile(pressure, velocity, reference):
    depth = np.linspace(BOTTOM + 0.01, TOP - 0.01, 99)
    points = np.column_stack((np.full_like(depth, -0.5), depth))
    pressure_values = np.asarray(uw.function.global_evaluate(pressure.sym[0], points)).reshape(-1)
    velocity_values = np.asarray(uw.function.global_evaluate(velocity.sym[1], points)).reshape(-1)
    exact_pressure = np.asarray(reference.evaluate("solution", points)).reshape(-1)
    exact_flux = np.full_like(depth, float(reference.flux))
    return np.column_stack((depth, pressure_values, exact_pressure, velocity_values, exact_flux))
# -

# + tags=["active-ipynb"]
# profile = sample_profile(pressure, velocity, reference)
# print(f"Maximum pressure error: {np.max(np.abs(profile[:, 1] - profile[:, 2])):.6g}")
# -

# ## Comparison figure

# +
def save_comparison(profile, output):
    if uw.mpi.rank == 0:
        plot = run_path(str(CASE / "postprocessing" / "plot_darcy.py"))["plot"]
        plot(profile, output)
# -

# + tags=["active-ipynb"]
# from IPython.display import SVG, display
#
# save_comparison(profile, figure)
# display(SVG(filename=str(figure)))
# -

# ## Command-line entry point

# + tags=["active-py"]
def solve(resolution, mesh_type, gravity):
    """Run the notebook stages and return the centerline comparison."""
    mesh, pressure, velocity = setup_mesh(resolution, mesh_type)
    permeability = set_permeability(mesh)
    darcy = setup_darcy(mesh, pressure, velocity, permeability, gravity)
    darcy.solve()
    reference = analytical_reference(mesh, gravity)
    return sample_profile(pressure, velocity, reference)


def run_demo(settings, output):
    """Solve the demo case and save its comparison figure."""
    profile = solve(**settings)
    save_comparison(profile, output)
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
# -
