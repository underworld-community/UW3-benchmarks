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
# # Stokes sinker
#
# Track the initial sinking speed of a dense inclusion. The equal-viscosity
# variant has a bounded-domain reference for comparison.
#
# See the [case README](../README.md) for the reference and validation scope.

# %% [markdown]
# ## Notebook location
#
# Run from the script directory, the case directory, or the repository root.

# %% tags=["active-ipynb"]
# import sys
# from pathlib import Path
#
# notebook_path = Path.cwd() / 'stokes_sinker_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmark_scripts/stokes_sinker_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmarks/stokes_sinker/benchmark_scripts/stokes_sinker_model.py'
# notebook_path = notebook_path.resolve(strict=True)
# sys.path.insert(0, str(notebook_path.parent))

# %% [markdown]
# ## Model and numerical setup

# %%
"""Track a dense circular inclusion settling in a bounded 2D Stokes flow."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw

from stokes_sinker_reference import uniform_viscosity_center_velocity

MIN_COORDS = (-1.0, 0.0)
MAX_COORDS = (1.0, 1.0)
CENTER = (0.0, 0.7)
RADIUS = 0.1
BACKGROUND_VISCOSITY = 1.0
BACKGROUND_DENSITY = 1.0
INCLUSION_DENSITY = 10.0
GRAVITY = 1.0
INCLUSION_VISCOSITIES = {"legacy": 10.0, "equal-viscosity": 1.0}


@dataclass(frozen=True)
class SinkerStep:
    variant: str
    resolution: int
    step: int
    time: float
    time_after: float
    x: float
    y: float
    ux: float
    uy: float
    x_after: float
    y_after: float
    uy_reference: float | None


def _tracer_point(tracer) -> np.ndarray:
    coordinates = uw.mpi.comm.allgather(np.asarray(tracer.coords))
    point = np.concatenate(coordinates, axis=0)
    if point.shape != (1, 2):
        raise RuntimeError(f"Expected exactly one center tracer, found {len(point)}.")
    return point


def solve(variant: str, resolution: int, steps: int = 1) -> list[SinkerStep]:
    """Run the Stokes solve and marker advection for the requested number of steps."""
    if resolution < 8 or steps < 1:
        raise ValueError("Use a resolution of at least 8 and at least one step.")

    mesh = uw.meshing.StructuredQuadBox(
        minCoords=MIN_COORDS, maxCoords=MAX_COORDS, elementRes=(resolution, resolution),
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1, continuous=True)
    swarm = uw.swarm.Swarm(mesh=mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2)
    swarm.populate(fill_param=2)
    distance_sq = ((np.asarray(swarm.coords) - np.asarray(CENTER))**2).sum(axis=1)
    material.data[:, 0] = (distance_sq < RADIUS**2).astype(int)

    tracer = uw.swarm.Swarm(mesh=mesh)
    tracer.add_particles_with_coordinates(np.array([CENTER]))

    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    viscosity = material.createMask([BACKGROUND_VISCOSITY, INCLUSION_VISCOSITIES[variant]])
    stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
    density = material.createMask([BACKGROUND_DENSITY, INCLUSION_DENSITY])
    stokes.bodyforce = sympy.Matrix([0.0, -GRAVITY * density])
    stokes.add_dirichlet_bc((0.0, None), "Left")
    stokes.add_dirichlet_bc((0.0, None), "Right")
    stokes.add_dirichlet_bc((None, 0.0), "Bottom")
    stokes.add_dirichlet_bc((None, 0.0), "Top")
    stokes.tolerance = 1.0e-8
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"

    reference = None
    if variant == "equal-viscosity":
        reference = uniform_viscosity_center_velocity(
            MAX_COORDS[0] - MIN_COORDS[0], MAX_COORDS[1] - MIN_COORDS[1],
            (CENTER[0] - MIN_COORDS[0], CENTER[1] - MIN_COORDS[1]), RADIUS,
            INCLUSION_DENSITY - BACKGROUND_DENSITY, GRAVITY, BACKGROUND_VISCOSITY,
        )

    results = []
    time = 0.0
    for step in range(steps):
        before = _tracer_point(tracer)
        stokes.solve()
        reason = stokes.snes.getConvergedReason()
        if reason <= 0:
            raise RuntimeError(f"Stokes sinker did not converge (PETSc SNES reason {reason}).")

        ux, uy = np.asarray(uw.function.global_evaluate(velocity.sym, before)).reshape(-1)
        dt = float(stokes.estimate_dt())
        if not np.isfinite(dt) or dt <= 0:
            raise RuntimeError(f"Stokes sinker returned an invalid timestep: {dt}.")
        swarm.advection(stokes.u.sym, dt, corrector=False, evalf=True)
        tracer.advection(stokes.u.sym, dt, corrector=False, evalf=True)
        after = _tracer_point(tracer)
        results.append(SinkerStep(
            variant, resolution, step, time, time + dt,
            *map(float, before[0]), float(ux), float(uy),
            *map(float, after[0]), reference if step == 0 else None,
        ))
        time += dt
    return results

# %% [markdown]
# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# %% tags=["active-ipynb"]
# variant = 'equal-viscosity'
# resolution = 24
# steps = 1

# %% [markdown]
# ## Run and inspect the benchmark

# %% tags=["active-ipynb"]
# history = solve(variant, resolution, steps=steps)
# history

# %% [markdown]
# ## Command-line entry point

# %%
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=INCLUSION_VISCOSITIES, default="legacy")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Optional CSV path for tracer results")
    args = parser.parse_args()
    if args.resolution < 8 or args.steps < 1:
        parser.error("Use a resolution of at least 8 and at least one step.")

    results = solve(args.variant, args.resolution, args.steps)
    if uw.mpi.rank == 0:
        for result in results:
            print(
                f"Step {result.step}: u_y = {result.uy:.6g}, "
                f"y: {result.y:.6g} → {result.y_after:.6g}"
            )
            if result.uy_reference is not None:
                print(f"Initial u_y Fourier reference = {result.uy_reference:.6g}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            rows = [asdict(result) for result in results]
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

# %% tags=["active-py"]
if __name__ == "__main__":
    main()
