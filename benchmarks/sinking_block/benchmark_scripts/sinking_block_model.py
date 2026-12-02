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
# # Sinking-block Stokes benchmark
#
# Measure the initial vertical velocity at the center of an equal-viscosity
# dense block and compare it with the independent Fourier reference.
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
# notebook_path = Path.cwd() / 'sinking_block_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmark_scripts/sinking_block_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmarks/sinking_block/benchmark_scripts/sinking_block_model.py'
# notebook_path = notebook_path.resolve(strict=True)
# sys.path.insert(0, str(notebook_path.parent))

# %% [markdown]
# ## Imports and case parameters

# %%
"""Measure initial vertical center velocity of a dense square block."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw

from sinking_block_reference import center_velocity


@dataclass(frozen=True)
class SinkingBlockCase:
    box_size_m: float
    block_size_m: float
    center_m: tuple[float, float]
    density_contrast: float
    gravity: float
    default_resolution: int


CASES = {
    "legacy": SinkingBlockCase(500e3, 100e3, (250e3, 400e3), 100.0, 9.81, 101),
    "aspect": SinkingBlockCase(512e3, 128e3, (256e3, 384e3), 32.0, 10.0, 32),
}
BACKGROUND_DENSITY = 3200.0  # kg/m³
VISCOSITY = 1.0e21  # Pa s, both materials
REFERENCE_MODES = 1024


@dataclass(frozen=True)
class SinkingBlockResult:
    variant: str
    resolution: int
    cell_size_m: float
    center_velocity_m_s: float
    reference_velocity_m_s: float
    relative_error: float


# %% [markdown]
# ## Benchmark inputs
#
# Choose the legacy particle-based block or the ASPECT-aligned coordinate mask.
# Both variants use the same viscosity in the block and the surrounding fluid.

# %% tags=["active-ipynb"]
# variant = 'aspect'
# resolution = 8

# %%
def prepare_case(variant: str, resolution: int | None = None):
    """Resolve the variant, resolution, and nondimensional block dimensions."""
    case = CASES[variant]
    if resolution is None:
        resolution = case.default_resolution
    if resolution < 8 or (variant == "aspect" and resolution % 8):
        raise ValueError("Use at least 8 cells and a multiple of 8 for the ASPECT case.")

    center_x, center_y = np.asarray(case.center_m) / case.box_size_m
    half_width = case.block_size_m / (2.0 * case.box_size_m)
    return case, resolution, (center_x, center_y), half_width

# %% tags=["active-ipynb"]
# case, resolution, block_center, half_width = prepare_case(variant, resolution)
# case

# %% [markdown]
# ## Mesh, velocity, and pressure
#
# Scale the box to a unit square. Resolve velocity with Q3 and pressure with Q2.

# %%
def build_fields(resolution: int):
    """Build the structured mesh, Stokes fields, and constant-viscosity solver."""
    mesh = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
        elementRes=(resolution, resolution),
        qdegree=3,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=3)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    return mesh, velocity, pressure, stokes

# %% tags=["active-ipynb"]
# mesh, velocity, pressure, stokes = build_fields(resolution)
# mesh

# %% [markdown]
# ## Mark the dense block
#
# The legacy variant marks particles in the block. The ASPECT variant uses
# coordinate bounds instead, with the block edges aligned to cell edges.

# %%
def mark_block(mesh, variant: str, block_center, half_width):
    """Return the block fraction and the optional material swarm."""
    center_x, center_y = block_center
    swarm = material = None
    if variant == "legacy":
        swarm = uw.swarm.Swarm(mesh=mesh)
        material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2)
        swarm.populate(fill_param=3)
        x, y = np.asarray(swarm.coords).T
        inside = (np.abs(x - center_x) <= half_width) & (np.abs(y - center_y) <= half_width)
        material.data[:, 0] = inside.astype(int)
        block_fraction = material.sym[1]
    else:
        x, y = mesh.X
        inside = (
            (x >= center_x - half_width) & (x <= center_x + half_width)
            & (y >= center_y - half_width) & (y <= center_y + half_width)
        )
        block_fraction = sympy.Piecewise((1, inside), (0, True))
    return block_fraction, swarm, material

# %% tags=["active-ipynb"]
# block_fraction, swarm, material = mark_block(mesh, variant, block_center, half_width)
# block_fraction

# %% [markdown]
# ## Form the Stokes equations and solve
#
# The block and surrounding fluid share a Newtonian viscosity. Gravity acts
# downward and the velocity normal to each wall is zero.

# %%
def configure_stokes(stokes, case, block_fraction) -> None:
    """Configure buoyancy and free-slip walls."""

    # Density is relative to the block contrast, so the dimensional velocity
    # scale is delta_rho * gravity * box_size**2 / viscosity.
    density = BACKGROUND_DENSITY / case.density_contrast + block_fraction
    stokes.bodyforce = sympy.Matrix([0, -density])
    stokes.add_dirichlet_bc((0.0, None), "Left")
    stokes.add_dirichlet_bc((0.0, None), "Right")
    stokes.add_dirichlet_bc((None, 0.0), "Bottom")
    stokes.add_dirichlet_bc((None, 0.0), "Top")
    stokes.tolerance = 1.0e-5
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"


def solve_stokes(stokes) -> None:
    """Solve the initial Stokes system and check PETSc convergence."""
    stokes.solve()
    reason = stokes.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(f"Sinking-block solve did not converge (PETSc SNES reason {reason}).")

# %% tags=["active-ipynb"]
# configure_stokes(stokes, case, block_fraction)
# stokes.bodyforce

# %% tags=["active-ipynb"]
# solve_stokes(stokes)

# %% [markdown]
# ## Compare the center velocity with the Fourier solution
#
# Convert the initial vertical velocity at the block center back to metres
# per second before comparing it with the independent reference.

# %%
def measure_center_speed(variant, resolution, case, block_center, velocity) -> SinkingBlockResult:
    """Measure center velocity and return its physical reference and relative error."""
    center_x, center_y = block_center
    sample_point = np.array([[center_x, center_y]])
    speed_scale = case.density_contrast * case.gravity * case.box_size_m**2 / VISCOSITY
    vertical = uw.function.global_evaluate(velocity.sym[1], sample_point)
    numerical = float(np.asarray(vertical).item()) * speed_scale
    reference = center_velocity(
        case.box_size_m, case.block_size_m, case.center_m, case.density_contrast,
        case.gravity, VISCOSITY, modes=REFERENCE_MODES,
    )
    return SinkingBlockResult(
        variant, resolution, case.box_size_m / resolution, numerical, reference,
        abs(numerical - reference) / abs(reference),
    )

# %% tags=["active-ipynb"]
# result = measure_center_speed(variant, resolution, case, block_center, velocity)
# result

# %% [markdown]
# ## Plot the center-velocity comparison

# %% tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# fig, ax = plt.subplots()
# ax.bar(["Underworld3", "Fourier reference"],
#        [result.center_velocity_m_s, result.reference_velocity_m_s])
# ax.set_ylabel("Signed vertical velocity (m/s)")
# plt.show()

# %% [markdown]
# ## Compose the same stages for the CLI and tests

# %%
def solve(variant: str, resolution: int | None = None) -> SinkingBlockResult:
    """Solve one initial Stokes system and compare with the Fourier reference."""
    case, resolution, block_center, half_width = prepare_case(variant, resolution)
    mesh, velocity, pressure, stokes = build_fields(resolution)
    block_fraction, swarm, material = mark_block(mesh, variant, block_center, half_width)
    configure_stokes(stokes, case, block_fraction)
    solve_stokes(stokes)
    return measure_center_speed(variant, resolution, case, block_center, velocity)

# %% [markdown]
# ## Command-line entry point

# %%
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=CASES, default="legacy")
    parser.add_argument("--resolution", type=int, nargs="+")
    parser.add_argument("--output", type=Path, help="Optional CSV path for the results")
    args = parser.parse_args()
    resolutions = args.resolution or [CASES[args.variant].default_resolution]
    if any(value < 8 or (args.variant == "aspect" and value % 8) for value in resolutions):
        parser.error("Use at least 8 cells and a multiple of 8 for the ASPECT case.")

    results = [solve(args.variant, resolution) for resolution in resolutions]
    if uw.mpi.rank == 0:
        for result in results:
            print(
                f"{result.variant} {result.resolution} x {result.resolution}: "
                f"v_y(center) = {result.center_velocity_m_s:.6g} m/s, "
                f"reference = {result.reference_velocity_m_s:.6g} m/s, "
                f"relative error = {result.relative_error:.6g}"
            )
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
