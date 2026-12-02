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

# # Groundwater flow and steady heat transport
#
# Compare vertical Darcy flux and steady temperature with the analytical
# uniform-column solution. Use the two-material variant to inspect the layer contrast.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Model and numerical setup

# +
"""Steady heat transport driven by a pressure gradient in a porous box."""

import argparse
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw


def solve(resolution=40, *, uniform=False):
    """Return temperatures and vertical fluxes on two interior transects."""
    mesh = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, -1.0), maxCoords=(4.0, 0.0),
        elementRes=(4 * resolution, resolution), qdegree=3,
    )
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    x, _ = mesh.X

    darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability = (
        2.0 if uniform else sympy.Piecewise((100.0, x <= 1.0), (1e-4, True))
    )
    darcy.add_dirichlet_bc(0.0, "Top")
    darcy.add_dirichlet_bc(1.0, "Bottom")
    darcy.tolerance = 1e-9
    darcy.solve()

    heat = uw.systems.Poisson(mesh, temperature)
    heat.constitutive_model = uw.constitutive_models.DiffusionModel
    heat.constitutive_model.Parameters.diffusivity = 1.0
    heat.f = -velocity.sym.dot(temperature.gradient())
    heat.add_dirichlet_bc(0.0, "Top")
    heat.add_dirichlet_bc(1.0, "Bottom")
    heat.tolerance = 1e-9
    heat.solve()

    depth = np.linspace(-0.98, -0.02, 97)
    columns = []
    expected_columns = ((0.5, 2.0), (3.5, 2.0)) if uniform else ((0.5, 100.0), (3.5, 1e-4))
    for x_pos, expected_flux in expected_columns:
        points = np.column_stack((np.full_like(depth, x_pos), depth))
        temp = np.asarray(uw.function.global_evaluate(temperature.sym[0], points)).reshape(-1)
        flux = np.asarray(uw.function.global_evaluate(-darcy.darcy_flux[1], points)).reshape(-1)
        projected_flux = np.asarray(
            uw.function.global_evaluate(velocity.sym[1], points)
        ).reshape(-1)
        # Exact only in the uniform case. In the two-material case these
        # profiles are the 1D limits obtained by omitting lateral conduction.
        column_reference = np.expm1(expected_flux * depth) / np.expm1(-expected_flux)
        columns.append(np.column_stack((
            points, temp, column_reference, flux, np.full_like(depth, expected_flux), projected_flux,
        )))
    return np.vstack(columns)
# -

# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# + tags=["active-ipynb"]
# resolution = 10
# uniform = True
# -

# ## Run and inspect the benchmark

# + tags=["active-ipynb"]
# profile = solve(resolution, uniform=uniform)
# profile[::20]
# -

# ## Command-line entry point

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=40, help="Elements in the vertical direction")
    parser.add_argument("--uniform", action="store_true", help="Use the one-dimensional reference case")
    parser.add_argument("--output", type=Path, default=Path("groundwater-heat.csv"))
    args = parser.parse_args()
    if args.resolution < 4:
        parser.error("--resolution must be at least 4")
    profile = solve(args.resolution, uniform=args.uniform)
    if uw.mpi.rank == 0:
        np.savetxt(args.output, profile, delimiter=",", comments="",
                   header=("x,y,temperature,reference_1d_temperature,vertical_flux,"
                           "exact_vertical_flux,projected_vertical_flux"))
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
