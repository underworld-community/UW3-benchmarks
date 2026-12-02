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
# ## Model and numerical setup

# %%
"""Blankenbach case 1a: isoviscous thermal convection at Rayleigh number 10,000."""

import argparse
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw


def solve(resolution=16, *, steps=5, perturbation=0.1, steady_tolerance=None):
    """Return a time series of Nusselt numbers and RMS velocity."""
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
        cellSize=1 / resolution, qdegree=3,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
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

    x, y = temperature.coords.T
    initial = np.clip(1 - y + perturbation * np.cos(np.pi * x) * np.sin(np.pi * y), 0, 1)
    temperature.array[...] = initial.reshape(-1, 1, 1)
    gradient = temperature.gradient()
    top_flux = uw.maths.BdIntegral(mesh, -gradient[1], "Top")
    bottom_flux = uw.maths.BdIntegral(mesh, -gradient[1], "Bottom")
    velocity_squared = uw.maths.Integral(mesh, velocity.sym.dot(velocity.sym))

    elapsed = 0.0
    results = []
    for _ in range(steps):
        stokes.solve(zero_init_guess=True)
        dt = float(min(0.5 * stokes.estimate_dt(), 0.25 / resolution**2))
        transport.solve(timestep=dt, zero_init_guess=False)
        elapsed += dt
        results.append((elapsed, float(top_flux.evaluate()), float(bottom_flux.evaluate()),
                        float(np.sqrt(velocity_squared.evaluate()))))
        if steady_tolerance is not None and len(results) > 3:
            current = np.array(results[-1][1:])
            previous = np.array(results[-2][1:])
            relative_change = np.abs(current - previous) / np.maximum(np.abs(current), 1e-12)
            if np.all(relative_change < steady_tolerance) and abs(current[0] - current[1]) < 0.01:
                break
    return np.array(results)

# %% [markdown]
# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# %% tags=["active-ipynb"]
# resolution = 6
# steps = 2
# perturbation = 0.0

# %% [markdown]
# ## Run and inspect the benchmark

# %% tags=["active-ipynb"]
# history = solve(resolution, steps=steps, perturbation=perturbation)
# history

# %% [markdown]
# ## Command-line entry point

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
