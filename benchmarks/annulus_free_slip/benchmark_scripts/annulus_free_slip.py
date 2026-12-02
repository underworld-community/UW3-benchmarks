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

# ## Model and numerical setup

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


def converged(solver, name):
    reason = solver.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(f"{name} failed (PETSc SNES reason {reason}).")


def solve(cell_size=0.075, rayleigh=1.0e6, steps=1, boundary="top-free-slip",
          rheology="linear", checkpoint_dir=None):
    """Advance the experiment and return measured velocities and temperature."""
    mesh = uw.meshing.AnnulusInternalBoundary(
        radiusInner=R_INNER, radiusInternal=R_INTERFACE, radiusOuter=R_OUTER,
        cellSize=cell_size, cellSize_Outer=cell_size, qdegree=3,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)

    radii = np.linalg.norm(temperature.coords, axis=1)
    theta = np.arctan2(temperature.coords[:, 1], temperature.coords[:, 0])
    depth = (radii - R_INNER) / (R_OUTER - R_INNER)
    temperature.data[:, 0] = 1.0 - depth + 0.02 * np.sin(15 * theta) * np.sin(np.pi * depth)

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

    if rheology == "yielding":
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

    speed_squared = velocity.sym.dot(velocity.sym)
    area = uw.maths.Integral(mesh, sympy.S.One).evaluate()
    outer_length = uw.maths.BdIntegral(mesh, sympy.S.One, "Upper").evaluate()
    inner_length = uw.maths.BdIntegral(mesh, sympy.S.One, "Lower").evaluate()
    bulk = uw.maths.Integral(mesh, speed_squared)
    outer_normal = uw.maths.BdIntegral(mesh, normal_speed**2, "Upper")
    outer_tangential = uw.maths.BdIntegral(mesh, speed_squared - normal_speed**2, "Upper")
    inner = uw.maths.BdIntegral(mesh, speed_squared, "Lower")
    mean_temperature = uw.maths.Integral(mesh, temperature.sym[0])

    swarm = None
    if checkpoint_dir is not None:
        if uw.mpi.rank == 0:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        uw.mpi.comm.Barrier()
        swarm = uw.swarm.Swarm(mesh=mesh)
        layer = uw.swarm.SwarmVariable("StartingLayer", swarm, 1)
        swarm.populate(fill_param=1)
        layer.data[:, 0] = np.linalg.norm(swarm.data, axis=1) <= R_INTERFACE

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

        result.append({
            "step": step,
            "time": elapsed,
            "bulk_speed_rms": np.sqrt(bulk.evaluate() / area),
            "outer_radial_speed_rms": np.sqrt(outer_normal.evaluate() / outer_length),
            "outer_tangential_speed_rms": np.sqrt(max(0.0, outer_tangential.evaluate() / outer_length)),
            "inner_speed_rms": np.sqrt(inner.evaluate() / inner_length),
            "mean_temperature": mean_temperature.evaluate() / area,
        })
        if swarm is not None:
            swarm.advection(velocity.sym, delta_t=dt)
            if step % 5 == 0 or step == steps:
                mesh.write_timestep(
                    "annulus", step, meshVars=[velocity, pressure, temperature], outputPath=str(checkpoint_dir),
                )
                swarm.write_timestep(
                    "annulus", "tracers", step, swarmVars=[layer], outputPath=str(checkpoint_dir),
                )
    return result
# -

# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# + tags=["active-ipynb"]
# cell_size = 0.2
# rayleigh = 1000.0
# boundary = 'top-free-slip'
# -

# ## Run and inspect the benchmark

# + tags=["active-ipynb"]
# diagnostics = solve(cell_size=cell_size, rayleigh=rayleigh, boundary=boundary)
# diagnostics[-1]
# -

# ## Command-line entry point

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
