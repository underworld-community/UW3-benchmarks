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

# # Bunge-inspired mantle convection in an annulus
#
# Check the radial temperature against the logarithmic conduction solution,
# then inspect the heat-flux diagnostics from a short convection run.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Imports and dimensional scales

# +
"""Run the repository's Bunge-inspired mantle-convection annulus."""

import argparse
import csv
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw


# The dimensional setup and reference scales are taken from the original script.
INNER_RADIUS = 3_480_000.0
OUTER_RADIUS = 6_370_000.0
INTERFACE_RADIUS = OUTER_RADIUS - 660_000.0
LENGTH = OUTER_RADIUS - INNER_RADIUS
SECONDS_PER_YEAR = 365.25 * 24 * 3600
TIME = LENGTH / (0.01 / SECONDS_PER_YEAR)
VISCOSITY = 1.0e22
TEMPERATURE = 3450.0 - 1060.0
SURFACE_TEMP = 1060.0 / TEMPERATURE
BASE_TEMP = 3450.0 / TEMPERATURE
DIFFUSIVITY = 1.0e-6 * TIME / LENGTH**2
BUOYANCY_COEFFICIENT = 4500.0 * 10.0 * LENGTH * TIME / VISCOSITY
EXPANSION = 2.5e-5 * TEMPERATURE
VARIANTS = {
    1: (1.7e24, 1.7e24),
    2: (5.8e22, 30 * 5.8e22),
    3: (5.8e22, 5.8e22),
    4: (7.0e21, 30 * 7.0e21),
}
# -

# ## Benchmark inputs
#
# Choose the mantle viscosity variant and outer-wall condition. Both examples use coarse meshes for a short run.

# + tags=["active-ipynb"]
# conduction_cell_size = 0.2
# convection_cell_size = 0.25
# variant = 3
# boundary = "no-slip"
# steps = 1
# checkpoint_dir = None
# -

# ## Build the annulus and fields
#
# Use the same geometry for both runs, including the stationary viscosity interface.

# +
def make_mesh(cell_size):
    """Create the annulus with the original embedded mantle interface."""
    return uw.meshing.AnnulusInternalBoundary(
        radiusInner=INNER_RADIUS / LENGTH,
        radiusInternal=INTERFACE_RADIUS / LENGTH,
        radiusOuter=OUTER_RADIUS / LENGTH,
        cellSize=cell_size,
        cellSize_Outer=cell_size,
        qdegree=3,
    )


def create_fields(cell_size):
    mesh = make_mesh(cell_size)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    return mesh, velocity, pressure, temperature
# -

# + tags=["active-ipynb"]
# mesh, velocity, pressure, temperature = create_fields(convection_cell_size)
# -

# ## Set the initial temperature
#
# Initialise the linear radial temperature profile with its angular perturbations.

# +
def initial_temperature(points):
    radius = np.linalg.norm(points, axis=1)
    theta = np.arctan2(points[:, 1], points[:, 0])
    kelvin = (
        3450.0 - TEMPERATURE * (radius - INNER_RADIUS / LENGTH)
        + 100.0 * np.sin(7 * theta)
        + 75.0 * np.sin(13 * theta)
        + 50.0 * np.cos(0.123 * theta + np.pi / 3)
        + 25.0 * np.cos(0.456 * theta + np.pi / 6)
    )
    return kelvin / TEMPERATURE


def initialise_temperature(temperature):
    temperature.data[:, 0] = initial_temperature(temperature.coords)
# -

# + tags=["active-ipynb"]
# initialise_temperature(temperature)
# -

# ## Set up Stokes and heat transport
#
# Select the mantle viscosity, apply radial buoyancy, and fix the wall temperatures.

# +
def set_thermal_boundaries(solver):
    solver.add_dirichlet_bc(BASE_TEMP, "Lower")
    solver.add_dirichlet_bc(SURFACE_TEMP, "Upper")


def require_convergence(solver, name):
    reason = solver.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(f"{name} failed (PETSc SNES reason {reason}).")


def mantle_viscosity(mesh, variant):
    """Return the viscosity expression and optional stationary material markers."""
    upper, lower = VARIANTS[variant]
    if upper == lower:
        return upper / VISCOSITY, None, None

    swarm = uw.swarm.Swarm(mesh=mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_continuous=True)
    swarm.populate(fill_param=2)
    material.data[:, 0] = np.linalg.norm(swarm.data, axis=1) <= INTERFACE_RADIUS / LENGTH
    return (upper * material.sym[0] + lower * material.sym[1]) / VISCOSITY, swarm, material


def configure_solvers(mesh, velocity, pressure, temperature, variant, boundary, cell_size):
    viscosity, swarm, material = mantle_viscosity(mesh, variant)
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
    stokes.saddle_preconditioner = 1.0 / viscosity

    x, y = mesh.X
    radius = sympy.sqrt(x**2 + y**2)
    normal = mesh.X / radius
    density_ratio = 1.0 - EXPANSION * (temperature.sym[0] - SURFACE_TEMP)
    bodyforce = -BUOYANCY_COEFFICIENT * density_ratio * normal
    stokes.add_dirichlet_bc((0.0, 0.0), "Lower")
    if boundary == "top-free-slip":
        # Keep the original volume penalty for the top radial velocity.
        surface = sympy.exp(-((radius / (OUTER_RADIUS / LENGTH) - 1) ** 2) * (1000 / cell_size))
        bodyforce -= 1.0e7 * velocity.sym.dot(normal) * normal * surface
    else:
        stokes.add_dirichlet_bc((0.0, 0.0), "Upper")
    stokes.bodyforce = bodyforce

    transport = uw.systems.AdvDiffusionSLCN(mesh, u_Field=temperature, V_fn=velocity, theta=0.5)
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    transport.constitutive_model.Parameters.diffusivity = DIFFUSIVITY
    set_thermal_boundaries(transport)

    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"
        transport.petsc_options["pc_type"] = "lu"
    return stokes, transport, swarm, material
# -

# + tags=["active-ipynb"]
# stokes, transport, swarm, material = configure_solvers(
#     mesh, velocity, pressure, temperature, variant, boundary, convection_cell_size,
# )
# -

# ## Prepare area and wall diagnostics
#
# The top Nusselt number normalises the mean outer temperature gradient by that of a conducting annulus.

# +
def prepare_diagnostics(mesh, velocity, temperature):
    x, y = mesh.X
    normal = mesh.X / sympy.sqrt(x**2 + y**2)
    area = float(uw.maths.Integral(mesh, sympy.S.One).evaluate())
    vrms_squared = uw.maths.Integral(mesh, velocity.sym.dot(velocity.sym))
    mean_temperature = uw.maths.Integral(mesh, temperature.sym[0])
    outward_gradient = (
        temperature.sym[0].diff(x) * normal[0] + temperature.sym[0].diff(y) * normal[1]
    )
    upper_gradient = uw.maths.BdIntegral(mesh, outward_gradient, "Upper")
    upper_length = float(uw.maths.BdIntegral(mesh, sympy.S.One, "Upper").evaluate())
    conducting_gradient = -1.0 / ((OUTER_RADIUS / LENGTH) * np.log(OUTER_RADIUS / INNER_RADIUS))

    def measure(step, elapsed):
        return {
            "step": step,
            "time_myr": elapsed * TIME / (SECONDS_PER_YEAR * 1.0e6),
            "rms_velocity_cm_per_year": np.sqrt(float(vrms_squared.evaluate()) / area),
            "mean_temperature_kelvin": float(mean_temperature.evaluate()) * TEMPERATURE / area,
            "upper_nusselt": float(upper_gradient.evaluate()) / (upper_length * conducting_gradient),
        }

    return measure
# -

# + tags=["active-ipynb"]
# measure = prepare_diagnostics(mesh, velocity, temperature)
# -

# ## Advance the convection model
#
# Solve Stokes before each transport step and record the measured state in physical units.

# +
def prepare_checkpoints(mesh, fields, swarm, material, checkpoint_dir):
    if checkpoint_dir is None:
        return None
    if uw.mpi.rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    uw.mpi.comm.Barrier()

    def save(step):
        mesh.write_timestep(
            "annulus", index=step, meshVars=fields, outputPath=str(checkpoint_dir),
        )
        if swarm is not None:
            swarm.write_timestep(
                "annulus", "material", step, swarmVars=[material], outputPath=str(checkpoint_dir),
            )

    return save


def advance_convection(stokes, transport, measure, steps, save=None):
    rows = []
    elapsed = 0.0
    for step in range(1, steps + 1):
        stokes.solve()
        require_convergence(stokes, "Annulus Stokes solve")
        dt = float(transport.estimate_dt())
        if not np.isfinite(dt) or dt <= 0:
            raise RuntimeError(f"Invalid annulus timestep: {dt}")
        transport.solve(timestep=dt)
        require_convergence(transport, "Annulus temperature solve")
        elapsed += dt

        rows.append(measure(step, elapsed))
        if save is not None and (step % 5 == 0 or step == steps):
            save(step)
    return rows
# -

# + tags=["active-ipynb"]
# save = prepare_checkpoints(mesh, [velocity, pressure, temperature], swarm, material, checkpoint_dir)
# history = advance_convection(stokes, transport, measure, steps, save)
# history[-1]
# -

# ## Set up the stationary conduction reference
#
# Suppress flow and solve a separate annulus with the same thermal boundary conditions.

# +
def configure_conduction(mesh):
    temperature = uw.discretisation.MeshVariable("T_conduction", mesh, 1, degree=3)
    solver = uw.systems.Poisson(mesh, u_Field=temperature)
    solver.constitutive_model = uw.constitutive_models.DiffusionModel
    solver.constitutive_model.Parameters.diffusivity = DIFFUSIVITY
    set_thermal_boundaries(solver)
    solver.tolerance = 1.0e-8
    return temperature, solver
# -

# + tags=["active-ipynb"]
# conduction_mesh = make_mesh(conduction_cell_size)
# conduction_temperature, conduction_solver = configure_conduction(conduction_mesh)
# -

# ## Solve the conducting annulus
#
# Solve for a stationary temperature field with no internal heat source.

# + tags=["active-ipynb"]
# conduction_solver.solve()
# require_convergence(conduction_solver, "Conducting annulus")
# -

# ## Compare with logarithmic conduction
#
# Sample away from the faceted walls and convert the maximum temperature difference to kelvin.

# +
def compare_conduction(temperature):
    # Sample away from the faceted wall so the comparison isolates the
    # temperature field, rather than extrapolation just outside the mesh.
    radii = np.linspace(INNER_RADIUS / LENGTH + 0.05, OUTER_RADIUS / LENGTH - 0.05, 31)
    angles = np.arange(8) * (np.pi / 4)
    r, theta = np.meshgrid(radii, angles)
    points = np.column_stack(((r * np.cos(theta)).ravel(), (r * np.sin(theta)).ravel()))
    known = SURFACE_TEMP + np.log((OUTER_RADIUS / LENGTH) / r.ravel()) / np.log(OUTER_RADIUS / INNER_RADIUS)
    numerical = np.asarray(uw.function.global_evaluate(temperature.sym[0], points)).reshape(-1)
    return float(TEMPERATURE * np.max(np.abs(numerical - known)))
# -

# + tags=["active-ipynb"]
# max_conduction_error = compare_conduction(conduction_temperature)
# print(f'Maximum conduction temperature error: {max_conduction_error:.4g} K')
# -

# ## Plot the outer-wall heat flux
#
# The conductive reference has unit Nusselt number.

# + tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# fig, ax = plt.subplots()
# ax.plot([row["time_myr"] for row in history], [row["upper_nusselt"] for row in history],
#         "o-", label="Upper wall")
# ax.axhline(1, color="black", linestyle=":", label="Conduction")
# ax.set(xlabel="Time (Myr)", ylabel="Nusselt number")
# ax.legend()
# plt.show()
# -

# ## Command-line entry point
#
# The CLI and regression tests call the same stages used above.

# +
def conduction_error(cell_size=0.2):
    """Return maximum radial temperature error (K) in the stationary limit."""
    mesh = make_mesh(cell_size)
    temperature, solver = configure_conduction(mesh)
    solver.solve()
    require_convergence(solver, "Conducting annulus")
    return compare_conduction(temperature)


def simulate(variant=3, boundary="no-slip", cell_size=0.075, steps=31, checkpoint_dir=None):
    """Return a row of global diagnostics after each solved step."""
    mesh, velocity, pressure, temperature = create_fields(cell_size)
    initialise_temperature(temperature)
    stokes, transport, swarm, material = configure_solvers(
        mesh, velocity, pressure, temperature, variant, boundary, cell_size,
    )
    measure = prepare_diagnostics(mesh, velocity, temperature)
    save = prepare_checkpoints(mesh, [velocity, pressure, temperature], swarm, material, checkpoint_dir)
    return advance_convection(stokes, transport, measure, steps, save)
# -

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, choices=tuple(VARIANTS), default=3)
    parser.add_argument("--boundary", choices=("no-slip", "top-free-slip"), default="no-slip")
    parser.add_argument("--cell-size", type=float, default=0.075, help="Target cell size in mantle thickness units")
    parser.add_argument("--steps", type=int, default=31)
    parser.add_argument("--output", type=Path, default=Path("bunge-annulus.csv"))
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--conduction-check", action="store_true", help="Run the stationary analytic reference check")
    args = parser.parse_args()
    if not np.isfinite(args.cell_size) or args.cell_size <= 0 or args.steps < 1:
        parser.error("Use a finite positive cell size and at least one step.")

    if args.conduction_check:
        error = conduction_error(args.cell_size)
        if uw.mpi.rank == 0:
            print(f"Maximum temperature error against stationary conduction: {error:.4g} K")
        return

    rows = simulate(args.variant, args.boundary, args.cell_size, args.steps, args.checkpoint_dir)
    if uw.mpi.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Completed {args.steps} steps; top Nusselt number {rows[-1]['upper_nusselt']:.4g}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
