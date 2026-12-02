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
# # King compressible convection
#
# Compare the truncated anelastic liquid approximation (TALA) and extended
# Boussinesq approximation (EBA). The default example checks the conductive state.
#
# See the [case README](../README.md) for the reference and validation scope.

# %% [markdown]
# ## Model and numerical setup

# %%
"""King compressible-convection case with the TALA or EBA approximation."""

import argparse
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw


class AnelasticViscosity(uw.constitutive_models.ViscousFlowModel):
    """Newtonian stress with the three-dimensional trace correction."""

    @property
    def flux(self):
        strain = self.grad_u
        return super().flux - (
            sympy.Rational(2, 3) * self.viscosity * sympy.trace(strain)
            * sympy.eye(strain.rows)
        )


def solve(formulation, resolution=16, *, steps=5, perturbation=0.1):
    """Return time, top and bottom Nusselt numbers, and RMS velocity."""
    rayleigh, dissipation, surface_temp = 1e4, 0.5, 0.091
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
        cellSize=1 / resolution, qdegree=3,
    )
    y = mesh.X[1]
    velocity = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    if formulation == "tala":
        density = sympy.exp(dissipation * (1 - y))
        stokes.constitutive_model = AnelasticViscosity
        stokes.constraints = sympy.Matrix([stokes.div_u - dissipation * velocity.sym[1]])
        adiabatic_temperature = temperature.sym[0] + surface_temp
    elif formulation == "eba":
        density = sympy.S.One
        stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
        adiabatic_temperature = temperature.sym[0]
    else:
        raise ValueError("formulation must be 'tala' or 'eba'")

    stokes.constitutive_model.Parameters.viscosity = 1.0
    # Absorb depth-only buoyancy into pressure. Only temperature departures
    # from the conductive profile drive the velocity.
    stokes.bodyforce = sympy.Matrix([0, rayleigh * density * (temperature.sym[0] - (1 - y))])
    for side in ("Left", "Right"):
        stokes.add_dirichlet_bc((0.0, None), side)
    for side in ("Top", "Bottom"):
        stokes.add_dirichlet_bc((None, 0.0), side)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1e-8
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"

    transport = uw.systems.AdvDiffusionSLCN(
        mesh, u_Field=temperature, V_fn=velocity, order=1, theta=0.5,
    )
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    diffusivity = 1 / density
    transport.constitutive_model.Parameters.diffusivity = diffusivity
    gradient = temperature.gradient()
    strain = stokes.strainrate
    stress = stokes.constitutive_model.flux
    viscous_heating = sum(stress[i, j] * strain[i, j] for i in range(2) for j in range(2))
    # The TALA energy equation has (1/rho) outside the Laplacian.
    # The correction cancels the extra gradient term from div(grad(T)/rho).
    transport.f = (
        dissipation / (rayleigh * density) * viscous_heating
        - dissipation * velocity.sym[1] * adiabatic_temperature
        - sympy.diff(diffusivity, y) * gradient[1]
    )
    transport.add_dirichlet_bc(0.0, "Top")
    transport.add_dirichlet_bc(1.0, "Bottom")

    x_nodes, y_nodes = temperature.coords.T
    initial = np.clip(
        1 - y_nodes + perturbation * np.cos(np.pi * x_nodes) * np.sin(np.pi * y_nodes), 0, 1
    )
    temperature.array[...] = initial.reshape(-1, 1, 1)
    top_flux = uw.maths.BdIntegral(mesh, -gradient[1], "Top")
    bottom_flux = uw.maths.BdIntegral(mesh, -gradient[1], "Bottom")
    speed_squared = uw.maths.Integral(mesh, velocity.sym.dot(velocity.sym))

    elapsed = 0.0
    results = []
    for _ in range(steps):
        stokes.solve(zero_init_guess=True)
        dt = float(min(0.5 * stokes.estimate_dt(), 0.25 / resolution**2))
        transport.solve(zero_init_guess=False, timestep=dt)
        elapsed += dt
        results.append((
            elapsed, float(top_flux.evaluate()), float(bottom_flux.evaluate()),
            float(np.sqrt(speed_squared.evaluate())),
        ))
    return np.array(results)

# %% [markdown]
# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# %% tags=["active-ipynb"]
# formulation = 'tala'  # Use 'eba' for the alternate formulation.
# resolution = 6
# steps = 2
# perturbation = 0.0

# %% [markdown]
# ## Run and inspect the benchmark

# %% tags=["active-ipynb"]
# history = solve(formulation, resolution=resolution, steps=steps, perturbation=perturbation)
# history

# %% [markdown]
# ## Command-line entry point

# %%
def main(default_formulation="tala"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formulation", choices=("tala", "eba"), default=default_formulation)
    parser.add_argument("--resolution", type=int, default=16)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.resolution < 4 or args.steps < 1:
        parser.error("Use at least four cells across and a positive step count.")
    series = solve(args.formulation, args.resolution, steps=args.steps)
    if uw.mpi.rank == 0:
        output = args.output or Path(f"king-{args.formulation}.csv")
        np.savetxt(output, series, delimiter=",", comments="",
                   header="time,nusselt_top,nusselt_bottom,rms_velocity")
        print(f"{args.formulation.upper()} last row: {series[-1]}")

# %% tags=["active-py"]
if __name__ == "__main__":
    main()
