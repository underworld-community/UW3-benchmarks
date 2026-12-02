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

# # Hot-pipe advection and diffusion
#
# Compare a transported temperature anomaly with the finite-interval reference.
# The example uses a velocity and diffusivity that make the advective shift visible.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Imports

# +
"""Advect and diffuse a hot band in a square with fixed wall temperatures."""

import argparse
from pathlib import Path

import numpy as np
# -

# ## Benchmark inputs
#
# This example moves the temperature peak visibly upward.

# + tags=["active-ipynb"]
# resolution = 24
# velocity = 1.0
# diffusivity = 0.05
# final_time = 0.12
# max_dt = 0.015
# -

# ## Build the mesh and fields
#
# The velocity is degree one and temperature is degree three.

# +
def create_fields(resolution):
    import underworld3 as uw

    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(resolution, resolution), minCoords=(0, 0), maxCoords=(1, 1), qdegree=3,
    )
    v = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    return mesh, v, temperature
# -

# + tags=["active-ipynb"]
# mesh, velocity_field, temperature = create_fields(resolution)
# -

# ## Set the initial band and configure transport
#
# The walls stay at 0.5. The transformed sine series gives the independent temperature reference.

# +
def reference_temperature(y, time, velocity, diffusivity):
    """Return the finite-interval advection-diffusion solution on 0 <= y <= 1."""
    y = np.atleast_1d(y)
    if time == 0:
        return 0.5 + 0.5 * ((y >= 0.3) & (y <= 0.7))

    # Subtract the wall temperature and transform to a pure heat equation.
    # The sine-series coefficient is the integral of the transformed hot band.
    a = velocity / (2 * diffusivity)
    modes = int(np.ceil(np.sqrt(36 / (diffusivity * time)) / np.pi))
    k = np.pi * np.arange(1, modes + 1)

    def primitive(z):
        return np.exp(-a * z) * (-a * np.sin(k * z) - k * np.cos(k * z)) / (a**2 + k**2)

    weights = (primitive(0.7) - primitive(0.3)) * np.exp(-diffusivity * k**2 * time)
    return 0.5 + np.exp(a * y - diffusivity * a**2 * time) * (np.sin(np.outer(y, k)) @ weights)


def initialise_fields(v, temperature, velocity, diffusivity):
    v.data[:] = (0.0, velocity)
    temperature.data[:, 0] = reference_temperature(temperature.coords[:, 1], 0, velocity, diffusivity)


def configure_transport(mesh, v, temperature, diffusivity):
    import underworld3 as uw

    transport = uw.systems.AdvDiffusionSLCN(mesh, u_Field=temperature, V_fn=v, theta=0.5)
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    transport.constitutive_model.Parameters.diffusivity = diffusivity
    transport.add_dirichlet_bc(0.5, "Bottom")
    transport.add_dirichlet_bc(0.5, "Top")
    return transport
# -

# + tags=["active-ipynb"]
# initialise_fields(velocity_field, temperature, velocity, diffusivity)
# transport = configure_transport(mesh, velocity_field, temperature, diffusivity)
# -

# ## Advance the temperature
#
# Choose equal steps no larger than the requested maximum.

# +
def advance_temperature(transport, time, max_dt):
    nsteps = int(np.ceil(time / max_dt))
    for _ in range(nsteps):
        transport.solve(timestep=time / nsteps)
# -

# + tags=["active-ipynb"]
# advance_temperature(transport, final_time, max_dt)
# -

# ## Compare the centreline with the analytical solution
#
# Measure both profiles at the same interior points.

# +
def compare_profile(temperature, time, velocity, diffusivity):
    import underworld3 as uw

    y = np.linspace(0.005, 0.995, 199)
    points = np.column_stack((np.full_like(y, 0.5), y))
    numerical = np.asarray(uw.function.global_evaluate(temperature.sym[0], points)).reshape(-1)
    exact = reference_temperature(y, time, velocity, diffusivity)
    return y, numerical, exact
# -

# + tags=["active-ipynb"]
# y, numerical, reference = compare_profile(temperature, final_time, velocity, diffusivity)
# print(f'Maximum temperature error: {np.max(np.abs(numerical - reference)):.6g}')
# print(f'Numerical peak location: {y[np.argmax(numerical)]:.6g}')
# -

# ## Plot the temperature profiles
#
# Both lines share the same centreline coordinates.

# + tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# fig, ax = plt.subplots()
# ax.plot(y, numerical, label="Underworld3")
# ax.plot(y, reference, "--", label="Analytical")
# ax.set(xlabel="Vertical position", ylabel="Temperature")
# ax.legend()
# plt.show()
# -

# ## Command-line entry point
#
# The CLI and regression tests call the same stages used above.

# +
def solve(resolution=32, velocity=1 / 64, diffusivity=1.0, time=0.02, max_dt=0.001):
    """Return y and both final profiles along the vertical centreline."""
    mesh, v, temperature = create_fields(resolution)
    initialise_fields(v, temperature, velocity, diffusivity)
    transport = configure_transport(mesh, v, temperature, diffusivity)
    advance_temperature(transport, time, max_dt)
    return compare_profile(temperature, time, velocity, diffusivity)
# -

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=32, help="Cells in each direction")
    parser.add_argument("--velocity", type=float, default=1 / 64, help="Prescribed upward velocity")
    parser.add_argument("--diffusivity", type=float, default=1.0)
    parser.add_argument("--time", type=float, default=0.02)
    parser.add_argument("--max-dt", type=float, default=0.001)
    parser.add_argument("--output", type=Path, default=Path("hot-pipe-profile.csv"))
    args = parser.parse_args()

    settings = (args.velocity, args.diffusivity, args.time, args.max_dt)
    if not all(np.isfinite(settings)) or args.resolution < 4 or min(settings[1:]) <= 0:
        parser.error("Use at least four cells and finite parameters with positive diffusivity, time, and max-dt.")
    if abs(args.velocity) / args.diffusivity > 100:
        parser.error("The sine-series reference requires |velocity| / diffusivity <= 100.")

    import underworld3 as uw

    y, numerical, exact = solve(args.resolution, *settings)
    if uw.mpi.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.output, np.column_stack((y, numerical, exact)), delimiter=",",
            header="y,temperature_underworld3,temperature_exact", comments="",
        )
        print(f"Time: {args.time:g}; maximum absolute temperature error: {np.max(np.abs(numerical - exact)):.4g}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
