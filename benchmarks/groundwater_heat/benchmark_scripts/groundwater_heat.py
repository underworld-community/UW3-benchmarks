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

# ## Imports

# +
"""Steady heat transport driven by a pressure gradient in a porous box."""

import argparse
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw
# -

# ## Benchmark inputs
#
# The uniform case gives a one-dimensional analytical reference.

# + tags=["active-ipynb"]
# resolution = 10
# uniform = True
# -

# ## Build the mesh and fields
#
# Align a vertical mesh line with the hydraulic conductivity jump.

# +
def create_fields(resolution):
    mesh = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, -1.0), maxCoords=(4.0, 0.0),
        elementRes=(4 * resolution, resolution), qdegree=3,
    )
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    return mesh, pressure, velocity, temperature
# -

# + tags=["active-ipynb"]
# mesh, pressure, velocity, temperature = create_fields(resolution)
# -

# ## Configure the Darcy solver
#
# Fix pressure at the horizontal walls. Choose a uniform or piecewise permeability.

# +
def configure_darcy(mesh, pressure, velocity, uniform):
    x, _ = mesh.X

    darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability = (
        2.0 if uniform else sympy.Piecewise((100.0, x <= 1.0), (1e-4, True))
    )
    darcy.add_dirichlet_bc(0.0, "Top")
    darcy.add_dirichlet_bc(1.0, "Bottom")
    darcy.tolerance = 1e-9
    return darcy
# -

# + tags=["active-ipynb"]
# darcy = configure_darcy(mesh, pressure, velocity, uniform)
# -

# ## Solve for pressure and Darcy flow
#
# The Darcy solve updates both pressure and the projected velocity used by the heat equation.

# + tags=["active-ipynb"]
# darcy.solve()
# -

# ## Set up the steady heat equation
#
# Use the projected Darcy velocity to advect temperature between fixed thermal boundaries.

# +
def configure_heat(mesh, temperature, velocity):
    heat = uw.systems.Poisson(mesh, temperature)
    heat.constitutive_model = uw.constitutive_models.DiffusionModel
    heat.constitutive_model.Parameters.diffusivity = 1.0
    heat.f = -velocity.sym.dot(temperature.gradient())
    heat.add_dirichlet_bc(0.0, "Top")
    heat.add_dirichlet_bc(1.0, "Bottom")
    heat.tolerance = 1e-9
    return heat
# -

# + tags=["active-ipynb"]
# heat = configure_heat(mesh, temperature, velocity)
# -

# ## Solve for temperature
#
# With the Darcy velocity fixed, solve the steady advection and diffusion equation.

# + tags=["active-ipynb"]
# heat.solve()
# -

# ## Compare the two vertical transects
#
# The reference neglects lateral conduction. It is exact only for uniform permeability.

# +
def compare_columns(temperature, velocity, darcy, uniform):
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

# + tags=["active-ipynb"]
# profile = compare_columns(temperature, velocity, darcy, uniform)
# profile[::20]
# -

# ## Plot the temperature transects
#
# Plot Underworld3 and reference temperatures for each column.

# + tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# fig, ax = plt.subplots()
# for column in np.unique(profile[:, 0]):
#     transect = profile[profile[:, 0] == column]
#     line, = ax.plot(transect[:, 1], transect[:, 2], label=f"Underworld3, x={column:g}")
#     ax.plot(transect[:, 1], transect[:, 3], "--", color=line.get_color(),
#             label=f"1D reference, x={column:g}")
# ax.set(xlabel="Vertical position", ylabel="Temperature")
# ax.legend()
# plt.show()
# -

# ## Command-line entry point
#
# The CLI and regression tests call the same stages used above.

# +
def solve(resolution=40, *, uniform=False):
    """Return temperatures and vertical fluxes on two interior transects."""
    mesh, pressure, velocity, temperature = create_fields(resolution)
    darcy = configure_darcy(mesh, pressure, velocity, uniform)
    darcy.solve()
    heat = configure_heat(mesh, temperature, velocity)
    heat.solve()
    return compare_columns(temperature, velocity, darcy, uniform)
# -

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
