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

# # Rotating cosine hill
#
# Advect a cosine hill through solid-body rotation. Compare the transported
# profile with the exact hill after a quarter turn.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Imports

# +
"""Transport an off-centre cosine hill in a rigidly rotating velocity field."""

import argparse
from pathlib import Path

import numpy as np
# -

# ## Benchmark inputs
#
# Use a quarter turn to inspect the phase and shape of the cosine hill.

# + tags=["active-ipynb"]
# resolution = 24
# turns = 0.25
# max_dt = 0.08
# degree = 2
# -

# ## Build the mesh and temperature field
#
# Mesh the square with triangles and define the prescribed rigid rotation.

# +
def create_fields(resolution, degree):
    import sympy
    import underworld3 as uw

    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(-0.5, -0.5), maxCoords=(0.5, 0.5), cellSize=1 / resolution, regular=False, qdegree=3,
    )
    x, y = mesh.X
    velocity = sympy.Matrix([[-y, x]])
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=degree)
    return mesh, velocity, temperature
# -

# + tags=["active-ipynb"]
# mesh, velocity, temperature = create_fields(resolution, degree)
# -

# ## Set the initial hill and configure transport
#
# Prescribe zero wall temperature and retain the small diffusivity for the high-Péclet case.

# +
def hill(x, y, time=0.0):
    """Exact rigid rotation of the initial hill in the zero-diffusivity limit."""
    c, s = np.cos(time), np.sin(time)
    xi, eta = (c * x + s * y - 1 / 6) / 0.2, (-s * x + c * y - 1 / 6) / 0.2
    values = 0.25 * (1 + np.cos(np.pi * xi)) * (1 + np.cos(np.pi * eta))
    return np.where(xi**2 + eta**2 <= 1, values, 0.0)


def initialise_temperature(temperature):
    temperature.data[:, 0] = hill(*temperature.coords.T)


def configure_transport(mesh, temperature, velocity):
    import underworld3 as uw

    transport = uw.systems.AdvDiffusionSLCN(mesh, u_Field=temperature, V_fn=velocity, theta=0.5)
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    transport.constitutive_model.Parameters.diffusivity = 1.0e-6
    for wall in ("Bottom", "Top", "Left", "Right"):
        transport.add_dirichlet_bc(0.0, wall)
    return transport
# -

# + tags=["active-ipynb"]
# initialise_temperature(temperature)
# transport = configure_transport(mesh, temperature, velocity)
# -

# ## Rotate the hill
#
# Integrate the prescribed angular motion through the requested fraction of a turn.

# +
def advance_temperature(transport, turns, max_dt):
    time = 2 * np.pi * turns
    nsteps = int(np.ceil(time / max_dt))
    for _ in range(nsteps):
        transport.solve(timestep=time / nsteps)
    return time
# -

# + tags=["active-ipynb"]
# time = advance_temperature(transport, turns, max_dt)
# -

# ## Compare with rigid rotation
#
# The independent reference rotates the initial shape without physical diffusion.

# +
def compare_fields(temperature, time):
    import underworld3 as uw

    grid = np.linspace(-0.495, 0.495, 100)
    x, y = np.meshgrid(grid, grid)
    points = np.column_stack((x.ravel(), y.ravel()))
    numerical = np.asarray(uw.function.global_evaluate(temperature.sym[0], points)).reshape(-1)
    reference = hill(*points.T, time=time)
    return points, numerical, reference
# -

# + tags=["active-ipynb"]
# points, numerical, reference = compare_fields(temperature, time)
# print(f'Maximum temperature error: {np.max(np.abs(numerical - reference)):.6g}')
# -

# ## Plot numerical and reference temperatures
#
# Use the same sampling grid and colour scale so shape and peak differences are visible.

# + tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# grid_size = np.unique(points[:, 0]).size
# x, y = (axis.reshape(grid_size, grid_size) for axis in points.T)
# fig, axes = plt.subplots(1, 2, layout="constrained")
# levels = np.linspace(0, 1, 21)
# for ax, values, title in zip(axes, (numerical, reference), ("Underworld3", "Rigid rotation")):
#     field = ax.contourf(x, y, values.reshape(grid_size, grid_size),
#                        levels=levels, cmap="cividis", extend="both")
#     ax.set(xlabel="x", ylabel="y", aspect="equal", title=title)
# fig.colorbar(field, ax=axes, label="Temperature")
# plt.show()
# -

# ## Command-line entry point
#
# The CLI and regression tests call the same stages used above.

# +
def solve(resolution=32, turns=1.0, max_dt=0.06, degree=2):
    """Return sample positions, numerical temperature, and pure-rotation reference."""
    mesh, velocity, temperature = create_fields(resolution, degree)
    initialise_temperature(temperature)
    transport = configure_transport(mesh, temperature, velocity)
    time = advance_temperature(transport, turns, max_dt)
    return compare_fields(temperature, time)
# -

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=32, help="Inverse of target mesh cell size")
    parser.add_argument("--turns", type=float, default=1)
    parser.add_argument("--max-dt", type=float, default=0.06)
    parser.add_argument("--degree", type=int, choices=(1, 2), default=2, help="Temperature interpolation degree")
    parser.add_argument("--output", type=Path, default=Path("rotating-cone.csv"))
    args = parser.parse_args()
    if args.resolution < 4 or not all(np.isfinite((args.turns, args.max_dt))) or min(args.turns, args.max_dt) <= 0:
        parser.error("Use resolution >= 4 and finite, positive turns and max-dt.")

    import underworld3 as uw

    points, numerical, reference = solve(args.resolution, args.turns, args.max_dt, args.degree)
    if uw.mpi.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.output, np.column_stack((points, numerical, reference)), delimiter=",",
            header="x,y,temperature_underworld3,temperature_rigid_rotation", comments="",
        )
        l2_error = np.linalg.norm(numerical - reference) / np.linalg.norm(reference)
        print(f"Turns: {args.turns:g}; relative L2 error against pure rotation: {l2_error:.4g}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
