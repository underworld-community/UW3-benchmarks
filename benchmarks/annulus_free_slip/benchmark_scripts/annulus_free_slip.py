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

# # Annulus with a free-slip outer wall
#
# Compare tangential flow at the outer surface with the no-slip configuration.
# The example uses fixed boundaries, a coarse mesh, and one time step.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Imports and annular radii

# +
"""Experimental fixed-boundary thermal convection in a circular annulus."""

import argparse
import csv
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw


R_INNER = 3480 / 2890
R_INTERFACE = (6370 - 660) / 2890
R_OUTER = 6370 / 2890
# -

# ## Benchmark inputs
#
# Use a reduced Rayleigh number for a short demonstration. The documented historical high-Rayleigh yielding run has a convergence limitation.

# + tags=["active-ipynb"]
# cell_size = 0.2
# rayleigh = 1000.0
# boundary = "top-free-slip"
# rheology = "linear"
# steps = 1
# checkpoint_dir = None
# -

# ## Build the annulus and fields
#
# Keep the mesh fixed and represent the material interface as an embedded circle.

# +
def create_fields(cell_size):
    mesh = uw.meshing.AnnulusInternalBoundary(
        radiusInner=R_INNER, radiusInternal=R_INTERFACE, radiusOuter=R_OUTER,
        cellSize=cell_size, cellSize_Outer=cell_size, qdegree=3,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)
    return mesh, velocity, pressure, temperature
# -

# + tags=["active-ipynb"]
# mesh, velocity, pressure, temperature = create_fields(cell_size)
# -

# ## Set the initial temperature
#
# The azimuthal perturbation vanishes on the hot inner and cold outer walls.

# +
def initialise_temperature(temperature):
    radii = np.linalg.norm(temperature.coords, axis=1)
    theta = np.arctan2(temperature.coords[:, 1], temperature.coords[:, 0])
    depth = (radii - R_INNER) / (R_OUTER - R_INNER)
    temperature.data[:, 0] = 1.0 - depth + 0.02 * np.sin(15 * theta) * np.sin(np.pi * depth)
# -

# + tags=["active-ipynb"]
# initialise_temperature(temperature)
# -

# ## Configure Stokes and heat transport
#
# Keep the lower wall at rest. The outer wall uses either no slip or a penalty against radial motion.

# +
def converged(solver, name):
    reason = solver.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(f"{name} failed (PETSc SNES reason {reason}).")


def configure_solvers(mesh, velocity, pressure, temperature, rayleigh, boundary):
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    stokes.add_dirichlet_bc((0.0, 0.0), "Lower")
    x, y = mesh.X
    radius = sympy.sqrt(x**2 + y**2)
    radial = mesh.X / radius
    normal_speed = velocity.sym.dot(radial)
    bodyforce = -rayleigh * (1.0 - temperature.sym[0]) * radial
    if boundary == "top-free-slip":
        width_factor = 1000.0 / mesh.get_min_radius()
        outer_layer = sympy.exp(-((radius - R_OUTER) / R_OUTER) ** 2 * width_factor)
        bodyforce -= 1.0e6 * normal_speed * radial * outer_layer
    else:
        stokes.add_dirichlet_bc((0.0, 0.0), "Upper")
    stokes.bodyforce = bodyforce
    stokes.tolerance = 1.0e-8
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"

    transport = uw.systems.AdvDiffusionSLCN(mesh, u_Field=temperature, V_fn=velocity, theta=0.5)
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    transport.constitutive_model.Parameters.diffusivity = 1.0
    transport.add_dirichlet_bc(1.0, "Lower")
    transport.add_dirichlet_bc(0.0, "Upper")

    return stokes, transport, radius, normal_speed
# -

# + tags=["active-ipynb"]
# stokes, transport, radius, normal_speed = configure_solvers(
#     mesh, velocity, pressure, temperature, rayleigh, boundary,
# )
# -

# ## Seed the optional yielding model
#
# Run a linear Stokes solve before switching to the strain-dependent upper mantle.

# +
def seed_yielding_rheology(stokes, radius):
    # Seed the nonlinear iteration with the fixed-viscosity solution.
    stokes.solve()
    converged(stokes, "Initial linear Stokes solve")
    yield_viscosity = 1000.0 / (2 * stokes.Unknowns.Einv2 + 1.0e-18)
    harmonic = 1.0 / (1.0 + 1.0 / yield_viscosity)
    upper_viscosity = sympy.Max(1.0e-3, sympy.Min(harmonic, 1.0e3))
    viscosity = sympy.Piecewise((1.0, radius <= R_INTERFACE), (upper_viscosity, True))
    stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
    stokes.saddle_preconditioner = 1.0 / viscosity
    stokes.tolerance = 1.0e-6
    stokes.petsc_options["snes_max_it"] = 500
# -

# + tags=["active-ipynb"]
# if rheology == "yielding":
#     seed_yielding_rheology(stokes, radius)
# -

# ## Prepare wall and bulk diagnostics
#
# Separate the outer radial and tangential speeds to detect leakage through the approximate free-slip wall.

# +
def prepare_diagnostics(mesh, velocity, temperature, normal_speed):
    speed_squared = velocity.sym.dot(velocity.sym)
    area = uw.maths.Integral(mesh, sympy.S.One).evaluate()
    outer_length = uw.maths.BdIntegral(mesh, sympy.S.One, "Upper").evaluate()
    inner_length = uw.maths.BdIntegral(mesh, sympy.S.One, "Lower").evaluate()
    bulk = uw.maths.Integral(mesh, speed_squared)
    outer_normal = uw.maths.BdIntegral(mesh, normal_speed**2, "Upper")
    outer_tangential = uw.maths.BdIntegral(mesh, speed_squared - normal_speed**2, "Upper")
    inner = uw.maths.BdIntegral(mesh, speed_squared, "Lower")
    mean_temperature = uw.maths.Integral(mesh, temperature.sym[0])

    def measure(step, elapsed):
        return {
            "step": step,
            "time": elapsed,
            "bulk_speed_rms": np.sqrt(bulk.evaluate() / area),
            "outer_radial_speed_rms": np.sqrt(outer_normal.evaluate() / outer_length),
            "outer_tangential_speed_rms": np.sqrt(max(0.0, outer_tangential.evaluate() / outer_length)),
            "inner_speed_rms": np.sqrt(inner.evaluate() / inner_length),
            "mean_temperature": mean_temperature.evaluate() / area,
        }

    return measure
# -

# + tags=["active-ipynb"]
# measure = prepare_diagnostics(mesh, velocity, temperature, normal_speed)
# -

# ## Advance heat and flow
#
# Solve the coupled system at each step. Advect optional diagnostic tracers after measuring the new thermal state.

# +
def prepare_tracers(mesh, velocity, pressure, temperature, steps, checkpoint_dir):
    if checkpoint_dir is None:
        return None
    if uw.mpi.rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    uw.mpi.comm.Barrier()
    swarm = uw.swarm.Swarm(mesh=mesh)
    layer = uw.swarm.SwarmVariable("StartingLayer", swarm, 1)
    swarm.populate(fill_param=1)
    layer.data[:, 0] = np.linalg.norm(swarm.data, axis=1) <= R_INTERFACE

    def advance_tracers(step, dt):
        swarm.advection(velocity.sym, delta_t=dt)
        if step % 5 == 0 or step == steps:
            mesh.write_timestep(
                "annulus", step, meshVars=[velocity, pressure, temperature], outputPath=str(checkpoint_dir),
            )
            swarm.write_timestep(
                "annulus", "tracers", step, swarmVars=[layer], outputPath=str(checkpoint_dir),
            )

    return advance_tracers


def advance_convection(stokes, transport, measure, steps, rheology, advance_tracers=None):
    elapsed = 0.0
    result = []
    for step in range(1, steps + 1):
        stokes.solve(zero_init_guess=(step == 1 and rheology == "linear"))
        converged(stokes, "Stokes solve")
        dt = float(transport.estimate_dt())
        if not np.isfinite(dt) or dt <= 0:
            raise RuntimeError(f"Invalid timestep: {dt}")
        transport.solve(timestep=dt)
        converged(transport, "Temperature solve")
        elapsed += dt

        result.append(measure(step, elapsed))
        if advance_tracers is not None:
            advance_tracers(step, dt)
    return result
# -

# + tags=["active-ipynb"]
# advance_tracers = prepare_tracers(mesh, velocity, pressure, temperature, steps, checkpoint_dir)
# diagnostics = advance_convection(stokes, transport, measure, steps, rheology, advance_tracers)
# -

# ## Inspect the boundary invariant
#
# For an impermeable wall the radial speed would vanish. Inspect its magnitude and the corresponding tangential motion.

# + tags=["active-ipynb"]
# diagnostics[-1]
# -

# ## Plot outer-wall speeds

# + tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# time = [row["time"] for row in diagnostics]
# fig, ax = plt.subplots()
# ax.plot(time, [row["outer_radial_speed_rms"] for row in diagnostics], "o-", label="Radial")
# ax.plot(time, [row["outer_tangential_speed_rms"] for row in diagnostics], "s--", label="Tangential")
# ax.set(xlabel="Time", ylabel="Outer-wall RMS speed")
# ax.legend()
# plt.show()
# -

# ## Command-line entry point
#
# The CLI and regression tests call the same stages used above.

# +
def solve(cell_size=0.075, rayleigh=1.0e6, steps=1, boundary="top-free-slip",
          rheology="linear", checkpoint_dir=None):
    """Advance the experiment and return measured velocities and temperature."""
    mesh, velocity, pressure, temperature = create_fields(cell_size)
    initialise_temperature(temperature)
    stokes, transport, radius, normal_speed = configure_solvers(
        mesh, velocity, pressure, temperature, rayleigh, boundary,
    )
    if rheology == "yielding":
        seed_yielding_rheology(stokes, radius)
    measure = prepare_diagnostics(mesh, velocity, temperature, normal_speed)
    advance_tracers = prepare_tracers(mesh, velocity, pressure, temperature, steps, checkpoint_dir)
    return advance_convection(stokes, transport, measure, steps, rheology, advance_tracers)
# -

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-size", type=float, default=0.075)
    parser.add_argument("--rayleigh", type=float, default=1.0e6)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--boundary", choices=("top-free-slip", "no-slip"), default="top-free-slip")
    parser.add_argument("--rheology", choices=("linear", "yielding"), default="linear")
    parser.add_argument("--output", type=Path, default=Path("annulus-free-slip.csv"))
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    if not all(np.isfinite((args.cell_size, args.rayleigh))) or min(args.cell_size, args.rayleigh) <= 0 or args.steps < 1:
        parser.error("Use positive finite cell size and Rayleigh number and at least one step.")

    rows = solve(args.cell_size, args.rayleigh, args.steps, args.boundary, args.rheology, args.checkpoint_dir)
    if uw.mpi.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        last = rows[-1]
        print(f"Completed {args.steps} steps. Outer wall radial speed RMS: {last['outer_radial_speed_rms']:.4g}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
