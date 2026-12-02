# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Blankenbach convection, case 1a
#
# Examine boundary Nusselt numbers and RMS velocity for thermal convection.
# Zero initial perturbation gives a conductive reference with unit Nusselt number.
#
# See the [case README](../README.md) for the reference and validation scope.

# %% [markdown]
# ## Imports

# %%
"""Blankenbach case 1a: isoviscous thermal convection at Rayleigh number 10,000."""

import argparse
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw

# %% [markdown]
# ## Benchmark inputs
#
# The default notebook checks the conductive limit. Set a nonzero perturbation to start convection.

# %% tags=["active-ipynb"]
# resolution = 6
# steps = 2
# perturbation = 0.0
# steady_tolerance = None

# %% [markdown]
# ## Build the mesh and fields
#
# Create a triangular unit square and fields for velocity, pressure and temperature.

# %%
def create_fields(resolution):
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
        cellSize=1 / resolution, qdegree=3,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    return mesh, velocity, pressure, temperature

# %% tags=["active-ipynb"]
# mesh, velocity, pressure, temperature = create_fields(resolution)

# %% [markdown]
# ## Set up the coupled solvers
#
# The Stokes body force uses the temperature anomaly. Its velocity advects heat in the transport solve.

# %%
def configure_solvers(mesh, velocity, pressure, temperature):
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.viscosity = 1.0
    # Absorb the conductive state's gradient force into the pressure. This
    # leaves the same continuum flow and avoids discrete hydrostatic drift.
    stokes.bodyforce = sympy.Matrix([0, 1e4 * (temperature.sym[0] - (1 - mesh.X[1]))])
    for side in ("Left", "Right"):
        stokes.add_dirichlet_bc((0.0, None), side)
    for side in ("Top", "Bottom"):
        stokes.add_dirichlet_bc((None, 0.0), side)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1e-8
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"

    transport = uw.systems.AdvDiffusionSLCN(
        mesh, u_Field=temperature, V_fn=velocity, order=1, theta=0.5
    )
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    transport.constitutive_model.Parameters.diffusivity = 1.0
    transport.add_dirichlet_bc(0.0, "Top")
    transport.add_dirichlet_bc(1.0, "Bottom")
    return stokes, transport

# %% tags=["active-ipynb"]
# stokes, transport = configure_solvers(mesh, velocity, pressure, temperature)

# %% [markdown]
# ## Set the initial temperature
#
# Start from the linear conducting profile and add a perturbation that vanishes on the horizontal walls.

# %%
def initialise_temperature(temperature, perturbation):
    x, y = temperature.coords.T
    initial = np.clip(1 - y + perturbation * np.cos(np.pi * x) * np.sin(np.pi * y), 0, 1)
    temperature.array[...] = initial.reshape(-1, 1, 1)

# %% tags=["active-ipynb"]
# initialise_temperature(temperature, perturbation)

# %% [markdown]
# ## Prepare boundary heat flux and velocity diagnostics
#
# Integrate the vertical temperature gradient on both horizontal walls and the squared speed over the unit square.

# %%
def prepare_diagnostics(mesh, velocity, temperature):
    gradient = temperature.gradient()
    top_flux = uw.maths.BdIntegral(mesh, -gradient[1], "Top")
    bottom_flux = uw.maths.BdIntegral(mesh, -gradient[1], "Bottom")
    velocity_squared = uw.maths.Integral(mesh, velocity.sym.dot(velocity.sym))

    def measure(elapsed):
        return (
            elapsed, float(top_flux.evaluate()), float(bottom_flux.evaluate()),
            float(np.sqrt(velocity_squared.evaluate())),
        )

    return measure

# %% tags=["active-ipynb"]
# measure = prepare_diagnostics(mesh, velocity, temperature)

# %% [markdown]
# ## Advance the convection model
#
# Solve Stokes, choose a timestep, then solve heat transport. Record the metrics after each step.

# %%
def advance_convection(stokes, transport, measure, resolution, steps, steady_tolerance):
    elapsed = 0.0
    results = []
    for _ in range(steps):
        stokes.solve(zero_init_guess=True)
        dt = float(min(0.5 * stokes.estimate_dt(), 0.25 / resolution**2))
        transport.solve(timestep=dt, zero_init_guess=False)
        elapsed += dt
        results.append(measure(elapsed))
        if steady_tolerance is not None and len(results) > 3:
            current = np.array(results[-1][1:])
            previous = np.array(results[-2][1:])
            relative_change = np.abs(current - previous) / np.maximum(np.abs(current), 1e-12)
            if np.all(relative_change < steady_tolerance) and abs(current[0] - current[1]) < 0.01:
                break
    return np.array(results)

# %% tags=["active-ipynb"]
# history = advance_convection(stokes, transport, measure, resolution, steps, steady_tolerance)

# %% [markdown]
# ## Inspect the conducting reference
#
# Pure conduction gives unit Nusselt number at both walls and zero flow.

# %% tags=["active-ipynb"]
# print("Time, top Nusselt, bottom Nusselt, RMS speed:")
# print(history[-1])

# %% [markdown]
# ## Plot the two wall heat fluxes

# %% tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# fig, ax = plt.subplots()
# ax.plot(history[:, 0], history[:, 1], "o-", label="Top")
# ax.plot(history[:, 0], history[:, 2], "s--", label="Bottom")
# ax.axhline(1, color="black", linestyle=":", label="Conduction")
# ax.set(xlabel="Time", ylabel="Nusselt number")
# ax.legend()
# plt.show()

# %% [markdown]
# ## Command-line entry point
#
# The CLI and regression tests call the same stages used above.

# %%
def solve(resolution=16, *, steps=5, perturbation=0.1, steady_tolerance=None):
    """Return a time series of Nusselt numbers and RMS velocity."""
    mesh, velocity, pressure, temperature = create_fields(resolution)
    stokes, transport = configure_solvers(mesh, velocity, pressure, temperature)
    initialise_temperature(temperature, perturbation)
    measure = prepare_diagnostics(mesh, velocity, temperature)
    return advance_convection(stokes, transport, measure, resolution, steps, steady_tolerance)

# %%
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=16)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--steady-tolerance", type=float)
    parser.add_argument("--output", type=Path, default=Path("blankenbach.csv"))
    args = parser.parse_args()
    if args.resolution < 4 or args.steps < 1:
        parser.error("Use at least four cells across and a positive step count.")
    result = solve(args.resolution, steps=args.steps, steady_tolerance=args.steady_tolerance)
    if uw.mpi.rank == 0:
        np.savetxt(args.output, result, delimiter=",", comments="",
                   header="time,nusselt_top,nusselt_bottom,rms_velocity")
        print(f"Steps: {len(result)}. Last row: {result[-1]}")

# %% tags=["active-py"]
if __name__ == "__main__":
    main()
