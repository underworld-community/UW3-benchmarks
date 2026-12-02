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

# # Two-layer Darcy flow
#
# Compare pressure and vertical flux across a permeability jump with the
# piecewise analytical solution. Set the permeability representation to
# `swarm` to try the particle-based variant.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Notebook location
#
# Run from the script directory or the repository root.

# + tags=["active-ipynb"]
# from pathlib import Path
#
# notebook_path = Path.cwd() / 'darcy_1d.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmarks/darcy_1d/benchmark_scripts/darcy_1d.py'
# notebook_path = notebook_path.resolve(strict=True)
# __file__ = str(notebook_path)
# -

# ## Choose the benchmark inputs

# +
"""Pressure-driven Darcy flow through two horizontal layers."""

import argparse
import math
from pathlib import Path
from runpy import run_path
import tomllib

import numpy as np
import sympy
import underworld3 as uw


CASE = Path(__file__).resolve().parents[1]
BOTTOM, TOP = -1.0, 0.0
INTERFACE, PRESSURE_DROP = -0.25, 0.5
K_LOWER, K_UPPER = 1e-4, 1.0


def read_inputs(path):
    """Read the editable model settings from TOML."""
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    if settings.keys() != {"resolution", "mesh_type", "gravity"}:
        raise ValueError("Set resolution, mesh_type, and gravity in the TOML file.")
    if type(settings["resolution"]) is not int or settings["resolution"] < 4:
        raise ValueError("resolution must be an integer of at least 4.")
    if settings["mesh_type"] not in ("simplex", "quad"):
        raise ValueError("mesh_type must be 'simplex' or 'quad'.")
    gravity = settings["gravity"]
    if type(gravity) not in (int, float) or not math.isfinite(gravity):
        raise ValueError("gravity must be a finite number.")
    return settings
# -

# Choose `piecewise` to set permeability by position or `swarm` to carry the
# two permeability values on particles. Edit the mesh and gravity in the TOML.

# + tags=["active-ipynb"]
# settings = read_inputs(CASE / "model_inputs" / "darcy.toml")
# permeability_field = "piecewise"
# -

# ## Set up the mesh and mesh variables
#
# Use quadratic pressure and linear velocity fields on the unit square.
# A quad mesh at the default resolution aligns the layer interface with element edges.

# +
def setup_mesh(resolution, mesh_type):
    bounds = dict(minCoords=(-1.0, BOTTOM), maxCoords=(0.0, TOP), qdegree=2)
    if mesh_type == "quad":
        mesh = uw.meshing.StructuredQuadBox(elementRes=(resolution, resolution), **bounds)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(
            cellSize=1 / resolution, regular=False, **bounds
        )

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
def set_permeability(mesh, permeability_field):
    swarm = material = None
    permeability = sympy.Piecewise((K_LOWER, mesh.X[1] < INTERFACE), (K_UPPER, True))
    if permeability_field == "swarm":
        swarm = uw.swarm.Swarm(mesh)
        material = uw.swarm.IndexSwarmVariable(
            "M", swarm, indices=2, proxy_continuous=False
        )
        swarm.populate(fill_param=2)
        with swarm.access(material):
            material.data[:, 0] = (swarm.data[:, 1] >= INTERFACE).astype(int)
        permeability = K_LOWER * material.sym[0] + K_UPPER * material.sym[1]
    return permeability, swarm, material
# -

# + tags=["active-ipynb"]
# permeability, swarm, material = set_permeability(mesh, permeability_field)
# permeability
# -

# ## Configure the Darcy equation and boundary conditions
#
# Set the pressure drop across the horizontal boundaries. The sides have zero
# normal flux, and there is no volumetric source.

# +
def setup_darcy(mesh, pressure, velocity, permeability, gravity):
    darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability = permeability
    darcy.constitutive_model.Parameters.s = sympy.Matrix([[0, -gravity]])
    darcy.f = 0.0
    darcy.add_dirichlet_bc(0.0, "Top")
    darcy.add_dirichlet_bc(PRESSURE_DROP, "Bottom")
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
# The pressure is continuous at the interface. Continuity of vertical flux
# determines the pressure gradient in each layer.

# +
def analytical_reference(mesh, gravity):
    return uw.analytic.TwoLayerDarcy(
        mesh, k_lower=K_LOWER, k_upper=K_UPPER, interface=INTERFACE,
        pressure_drop=PRESSURE_DROP, gravity=gravity, bottom=BOTTOM, top=TOP,
    )
# -

# + tags=["active-ipynb"]
# reference = analytical_reference(mesh, settings["gravity"])
# print(f"Analytical vertical flux: {float(reference.flux):.6g}")
# -

# ## Compare pressure and vertical flux
#
# Sample both solutions on the vertical centerline, just inside the pressure boundaries.

# +
def sample_profile(pressure, velocity, reference):
    depth = np.linspace(BOTTOM + 0.01, TOP - 0.01, 99)
    points = np.column_stack((np.full_like(depth, -0.5), depth))
    numerical_pressure = np.asarray(
        uw.function.global_evaluate(pressure.sym[0], points)
    ).reshape(-1)
    vertical_flux = np.asarray(
        uw.function.global_evaluate(velocity.sym[1], points)
    ).reshape(-1)
    exact_pressure = np.asarray(reference.evaluate("solution", points)).reshape(-1)
    return np.column_stack(
        (depth, numerical_pressure, exact_pressure, vertical_flux, np.full_like(depth, float(reference.flux)))
    )
# -

# + tags=["active-ipynb"]
# profile = sample_profile(pressure, velocity, reference)
# print(f'Maximum pressure error: {np.max(np.abs(profile[:, 1] - profile[:, 2])):.6g}')
# -

# ## Comparison figure

# + tags=["active-ipynb"]
# from IPython.display import SVG, display
#
# figure = CASE / 'output' / 'figures' / 'darcy_profile.svg'
# figure.parent.mkdir(parents=True, exist_ok=True)
# plot_profile = run_path(str(CASE / 'postprocessing' / 'plot_darcy_1d.py'))['plot_profile']
# plot_profile(profile, figure)
# display(SVG(filename=str(figure)))
# -

# ## Command-line entry point

# + tags=["active-py"]
def solve(resolution=20, *, permeability_field="piecewise", mesh_type="simplex", gravity=0.0):
    """Run the notebook stages and return the centerline comparison."""
    mesh, pressure, velocity = setup_mesh(resolution, mesh_type)
    reference = analytical_reference(mesh, gravity)
    permeability, swarm, material = set_permeability(mesh, permeability_field)
    darcy = setup_darcy(mesh, pressure, velocity, permeability, gravity)
    darcy.solve()
    return sample_profile(pressure, velocity, reference)


def main(*, legacy=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=None if legacy else CASE / "model_inputs" / "darcy.toml")
    parser.add_argument("--resolution", type=int, help="Elements per side or inverse cell size")
    parser.add_argument("--mesh", choices=("simplex", "quad"))
    parser.add_argument("--permeability", default="piecewise", choices=("piecewise", "swarm"))
    parser.add_argument("--gravity", type=float, help="Gravity term in the Darcy flux law")
    parser.add_argument("--output", default=Path("darcy-profile.csv") if legacy else None,
                        type=Path, help="Optional CSV export")
    parser.add_argument("--figure", type=Path, default=None if legacy else
                        CASE / "output" / "figures" / "darcy_profile.svg")
    args = parser.parse_args()
    try:
        settings = read_inputs(args.inputs) if args.inputs else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for key, value in (("resolution", args.resolution), ("mesh_type", args.mesh), ("gravity", args.gravity)):
        if value is not None:
            settings[key] = value
    if settings.get("resolution", 20) < 4:
        parser.error("--resolution must be at least 4")
    if not math.isfinite(settings.get("gravity", 0.0)):
        parser.error("--gravity must be finite")
    data = solve(**settings, permeability_field=args.permeability)
    if uw.mpi.rank == 0:
        print(f"Maximum pressure error: {np.max(np.abs(data[:, 1] - data[:, 2])):.6g}")
        if args.output:
            np.savetxt(
                args.output, data, delimiter=",",
                header="y,pressure,exact_pressure,vertical_flux,exact_vertical_flux", comments="",
            )
            print(f"Wrote {args.output}")
        if args.figure:
            plot_profile = run_path(str(CASE / "postprocessing" / "plot_darcy_1d.py"))["plot_profile"]
            args.figure.parent.mkdir(parents=True, exist_ok=True)
            plot_profile(data, args.figure)
            print(f"Wrote {args.figure}")


if __name__ == "__main__":
    main()
# -
