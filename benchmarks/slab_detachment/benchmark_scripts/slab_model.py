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
# # Slab detachment
#
# Compare the initial slab width with the width after the first time step.
# The short linear run checks initialization and early thinning.
#
# See the [case README](../README.md) for the reference and validation scope.

# %% [markdown]
# ## Scaling and benchmark inputs

# %%
"""A dense slab necks as it sinks into a less viscous mantle."""

import argparse
import csv
from pathlib import Path

from mpi4py import MPI
import numpy as np
import sympy
import underworld3 as uw

HEIGHT_M = 660_000.0
HEIGHT_KM = HEIGHT_M / 1_000
WIDTH_KM = 1_000.0
REFERENCE_SPEED = 1e-11
REFERENCE_VISCOSITY = 1e22
MANTLE_VISCOSITY = 1e21 / REFERENCE_VISCOSITY
TIME_SCALE_S = HEIGHT_M / REFERENCE_SPEED
STRESS_SCALE = REFERENCE_VISCOSITY / TIME_SCALE_S
GRAVITY = 9.81
TRACER_COUNT = 20

# %% tags=["active-ipynb"]
# # The short linear run is convenient for inspecting the setup.
# cell_size_km = 20
# steps = 1
# nonlinear = False

# %% [markdown]
# ## Create the mesh and variables
#
# Use the 1,000 km by 660 km box from the reference setup. The computational
# coordinates are scaled by the box height.

# %%
def make_slab_mesh(cell_size_km):
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(int(WIDTH_KM / cell_size_km), int(HEIGHT_KM / cell_size_km)),
        minCoords=(0, 0),
        maxCoords=(WIDTH_KM / HEIGHT_KM, 1),
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    return mesh, velocity, pressure

# %% tags=["active-ipynb"]
# mesh, velocity, pressure = make_slab_mesh(cell_size_km)

# %% [markdown]
# ## Set up Stokes flow and boundary conditions
#
# The sidewalls are no-slip. The top and bottom are impermeable and free-slip.

# %%
def make_slab_solver(mesh, velocity, pressure):
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.add_dirichlet_bc((0.0, 0.0), "Left")
    stokes.add_dirichlet_bc((0.0, 0.0), "Right")
    stokes.add_dirichlet_bc((None, 0.0), "Top")
    stokes.add_dirichlet_bc((None, 0.0), "Bottom")
    stokes.tolerance = 1e-5
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"
    return stokes

# %% tags=["active-ipynb"]
# stokes = make_slab_solver(mesh, velocity, pressure)

# %% [markdown]
# ## Assign materials and seed the edge tracers
#
# The material swarm marks the dense lid and slab. Separate passive tracer
# lines start on the two sides of the 80 km slab.

# %%
def make_slab_materials(mesh):
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2)
    swarm.populate(fill_param=2)
    x, y = np.asarray(swarm.coords).T * HEIGHT_KM
    slab = (y >= 580) | ((y >= 330) & (x >= 460) & (x <= 540))
    with swarm.access(material):
        material.data[:, 0] = slab.astype(int)
    return swarm, material


def make_edge_tracers(mesh):
    tracer_y = np.linspace(580, 330, TRACER_COUNT) / HEIGHT_KM
    left_swarm, right_swarm = uw.swarm.Swarm(mesh), uw.swarm.Swarm(mesh)
    for tracers, edge_x in ((left_swarm, 460), (right_swarm, 540)):
        tracer_x = np.full_like(tracer_y, edge_x / HEIGHT_KM)
        tracers.add_particles_with_coordinates(np.column_stack([tracer_x, tracer_y]))
    return left_swarm, right_swarm

# %% tags=["active-ipynb"]
# swarm, material = make_slab_materials(mesh)
# left_swarm, right_swarm = make_edge_tracers(mesh)

# %% [markdown]
# ## Apply buoyancy and solve the initial linear system
#
# The density contrast drives sinking. A constant slab viscosity initializes
# the flow before selecting the rheology for the timestep loop.

# %%
def initialize_slab(stokes, material):
    density_force = GRAVITY * HEIGHT_M / STRESS_SCALE
    force = material.createMask([3150 * density_force, 3300 * density_force])
    stokes.bodyforce = sympy.Matrix([0, -force])
    params = stokes.constitutive_model.Parameters
    initial_viscosity = material.createMask([MANTLE_VISCOSITY, 1e24 / REFERENCE_VISCOSITY])
    params.shear_viscosity_0 = initial_viscosity
    stokes.saddle_preconditioner = 1 / initial_viscosity
    stokes.solve(zero_init_guess=True)
    if not stokes.has_solution:
        raise RuntimeError("Stokes initialization did not converge")

# %% tags=["active-ipynb"]
# initialize_slab(stokes, material)

# %% [markdown]
# ## Choose the evolved slab rheology
#
# The nonlinear variant uses the original power-law exponent of 4 and
# viscosity bounds of 10²¹ and 10²⁵ Pa s.

# %%
def set_slab_rheology(stokes, material, nonlinear):
    params = stokes.constitutive_model.Parameters
    if nonlinear:
        # The n=4 power law and viscosity bounds from the original model.
        prefactor = 4.75e11 / (STRESS_SCALE * TIME_SCALE_S**0.25)
        power_law = prefactor * stokes.Unknowns.Einv2**(-0.75)
        slab_viscosity = sympy.Max(
            sympy.Min(power_law, 1e25 / REFERENCE_VISCOSITY), MANTLE_VISCOSITY
        )
    else:
        slab_viscosity = 2e23 / REFERENCE_VISCOSITY
    viscosity = material.createMask([MANTLE_VISCOSITY, slab_viscosity])
    params.shear_viscosity_0 = viscosity
    stokes.saddle_preconditioner = 1 / viscosity

# %% tags=["active-ipynb"]
# set_slab_rheology(stokes, material, nonlinear)

# %% [markdown]
# ## Measure neck width and advance the solution
#
# Record the gap between the innermost tracers before and after advection.
# Each step solves Stokes flow and moves the swarms by half the estimated
# timestep.

# %%
def tracer_statistics(swarm):
    """Find the neck diagnostic and centroid with all ranks contributing."""
    coords = np.asarray(swarm.coords)
    comm = uw.mpi.comm
    count = comm.allreduce(len(coords), op=MPI.SUM)
    if not count:
        raise RuntimeError("No slab-edge tracers remain in the domain")
    min_x = comm.allreduce(float(coords[:, 0].min(initial=np.inf)), op=MPI.MIN)
    max_x = comm.allreduce(float(coords[:, 0].max(initial=-np.inf)), op=MPI.MAX)
    mean = comm.allreduce(coords.sum(axis=0), op=MPI.SUM) / count
    return min_x, max_x, mean, count


def evolve_slab(stokes, velocity, swarm, left_swarm, right_swarm, steps):
    seconds_per_myr = float((1 * uw.units.megayear).to("second").magnitude)
    elapsed = 0.0
    for step in range(steps + 1):
        _, left_edge, left_mean, left_count = tracer_statistics(left_swarm)
        right_edge, _, right_mean, right_count = tracer_statistics(right_swarm)
        yield {
            "step": step,
            "time_myr": elapsed * TIME_SCALE_S / seconds_per_myr,
            "neck_width_km": (right_edge - left_edge) * HEIGHT_KM,
            "midpoint_x_km": 0.5 * (left_edge + right_edge) * HEIGHT_KM,
            "mean_tracer_y_km": 0.5 * (left_mean[1] + right_mean[1]) * HEIGHT_KM,
            "left_tracer_count": left_count,
            "right_tracer_count": right_count,
        }
        if step == steps:
            break

        stokes.solve(zero_init_guess=False)
        if not stokes.has_solution:
            raise RuntimeError(f"Stokes solve failed at step {step}")
        dt = 0.5 * stokes.estimate_dt()
        for particles in (swarm, left_swarm, right_swarm):
            particles.advection(velocity.sym, dt, corrector=False, evalf=True)
        elapsed += dt

# %% tags=["active-ipynb"]
# diagnostics = list(evolve_slab(stokes, velocity, swarm, left_swarm, right_swarm, steps))
# diagnostics

# %% [markdown]
# ## Plot the neck width through time

# %% tags=["active-ipynb"]
# if uw.mpi.rank == 0:
#     import matplotlib.pyplot as plt
#
#     fig, ax = plt.subplots()
#     ax.plot(
#         [row["time_myr"] for row in diagnostics],
#         [row["neck_width_km"] for row in diagnostics],
#         marker="o",
#     )
#     ax.set(xlabel="Time (Myr)", ylabel="Neck width (km)")
#     plt.show()

# %% [markdown]
# ## Reusable benchmark runner
#
# The script and numerical tests compose the same stages as the notebook.

# %%
def run_slab(cell_size_km=20, steps=1, *, nonlinear=False):
    """Run from the original initial condition and yield per-step diagnostics."""
    mesh, velocity, pressure = make_slab_mesh(cell_size_km)
    stokes = make_slab_solver(mesh, velocity, pressure)
    swarm, material = make_slab_materials(mesh)
    left_swarm, right_swarm = make_edge_tracers(mesh)
    initialize_slab(stokes, material)
    set_slab_rheology(stokes, material, nonlinear)
    yield from evolve_slab(stokes, velocity, swarm, left_swarm, right_swarm, steps)

# %% [markdown]
# ## Command-line entry point

# %%
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-size-km", type=float, default=20)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--nonlinear", action="store_true", help="Use the original n=4 slab rheology")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "output" / "metrics.csv")
    args = parser.parse_args()
    if not 0 < args.cell_size_km <= 40:
        parser.error("cell size must be positive and no greater than 40 km to resolve the slab")
    if args.steps < 1:
        parser.error("steps must be positive")

    rows = list(run_slab(args.cell_size_km, args.steps, nonlinear=args.nonlinear))
    if uw.mpi.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.output}")

# %% tags=["active-py"]
if __name__ == "__main__":
    main()
