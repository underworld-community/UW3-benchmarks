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
# # Viscoplastic brick compression
#
# Inspect the flux balance and strain-rate profile around a weak brick. Start
# with the linear check before exploring the friction-angle variants.
#
# See the [case README](../README.md) for the reference and validation scope.

# %% [markdown]
# ## Scaling and benchmark inputs

# %%
"""Viscoplastic compression around a weak brick in a 40 km by 10 km box."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import sympy
import underworld3 as uw

HEIGHT_METRES = 10_000.0
SIDE_SPEED = 2e-11
VISCOSITY = 1e20
STRAIN_RATE = SIDE_SPEED / HEIGHT_METRES
STRESS = VISCOSITY * STRAIN_RATE
INITIAL_BACKGROUND_VISCOSITY = 1e25 / VISCOSITY
MINIMUM_VISCOSITY_OFFSET = 1e19 / VISCOSITY
COHESION = 40e6 / STRESS
HYDROSTATIC_PRESSURE = 2700 * 9.81 * HEIGHT_METRES / STRESS
PROFILE_HEIGHTS = (0.10, 0.15)

# %% tags=["active-ipynb"]
# resolution = 16
# # Set a friction angle in degrees to try the experimental nonlinear solve.
# friction = None

# %% [markdown]
# ## Create the mesh and fields
#
# Use the 40 km by 10 km box with quadratic velocity and linear pressure.
# A quadratic field stores the strain-rate invariant for sampling.

# %%
def make_brick_mesh(resolution):
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4 * resolution, resolution), minCoords=(0, 0), maxCoords=(4, 1)
    )
    v = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    strain = uw.discretisation.MeshVariable("SR", mesh, 1, degree=2)
    return mesh, v, p, strain

# %% tags=["active-ipynb"]
# mesh, v, p, strain = make_brick_mesh(resolution)

# %% [markdown]
# ## Set up Stokes flow and boundary conditions
#
# The sidewalls move inward, the bottom is impermeable and free-slip, and
# the top is traction-free.

# %%
def make_brick_solver(mesh, v, p):
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.add_dirichlet_bc((None, 0.0), "Bottom")
    stokes.add_dirichlet_bc((1.0, 0.0), "Left")
    stokes.add_dirichlet_bc((-1.0, 0.0), "Right")
    stokes.bodyforce = sympy.Matrix([0, -HYDROSTATIC_PRESSURE])
    stokes.tolerance = 1e-10
    stokes.petsc_options["snes_max_it"] = 500
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"
    return stokes

# %% tags=["active-ipynb"]
# stokes = make_brick_solver(mesh, v, p)

# %% [markdown]
# ## Mark the weak brick
#
# A particle swarm assigns the low-viscosity inclusion at the center of
# the bottom boundary.

# %%
def make_brick_materials(mesh):
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("material", swarm, indices=2, proxy_degree=1)
    swarm.populate(fill_param=2)
    with swarm.access(material):
        points = swarm.coords
        brick = (points[:, 1] <= 0.0625) & (np.abs(points[:, 0] - 2.0) <= 0.0625)
        material.data[:, 0] = np.where(brick, 0, 1)
    return swarm, material

# %% tags=["active-ipynb"]
# swarm, material = make_brick_materials(mesh)

# %% [markdown]
# ## Prepare the strain-rate projection and flux diagnostic

# %%
def make_brick_diagnostics(mesh, v, strain, stokes):
    projection = uw.systems.Projection(mesh, strain)
    projection.uw_function = stokes.Unknowns.Einv2
    projection.smoothing = 0
    projection.petsc_options.delValue("ksp_monitor")
    x = np.linspace(1e-6, 4 - 1e-6, 5001)
    samples = np.vstack([np.column_stack([x, np.full_like(x, y)]) for y in PROFILE_HEIGHTS])
    top_flux = uw.maths.BdIntegral(mesh, v.sym[1], "Top")
    return projection, x, samples, top_flux

# %% tags=["active-ipynb"]
# projection, x, samples, top_flux = make_brick_diagnostics(mesh, v, strain, stokes)

# %% [markdown]
# ## Solve the linear initialization

# %%
def solve_linear_brick(stokes, material):
    params = stokes.constitutive_model.Parameters
    params.shear_viscosity_0 = material.createMask([1.0, INITIAL_BACKGROUND_VISCOSITY])
    stokes.solve(zero_init_guess=True)
    if not stokes.has_solution:
        raise RuntimeError("Linear initialization failed")

# %% tags=["active-ipynb"]
# solve_linear_brick(stokes, material)

# %% [markdown]
# ## Try the viscoplastic rheology
#
# Use the linear solution as the starting guess. Leave the friction
# input unset to inspect just the verified linear case.

# %%
def solve_plastic_brick(mesh, stokes, material, friction):
    params = stokes.constitutive_model.Parameters
    lithostatic = HYDROSTATIC_PRESSURE * (1 - mesh.X[1])
    # Preserve the legacy angle conversion until the case is matched to the reference.
    angle = np.arctan(np.radians(friction))
    yield_stress = COHESION * np.cos(angle) + lithostatic * np.sin(angle)
    plastic_viscosity = yield_stress / (2 * stokes.Unknowns.Einv2 + 1e-18)
    background = MINIMUM_VISCOSITY_OFFSET + 1 / (
        1 / plastic_viscosity + 1 / INITIAL_BACKGROUND_VISCOSITY
    )
    params.shear_viscosity_0 = material.createMask([1.0, background])
    stokes.solve(zero_init_guess=False)
    if not stokes.has_solution:
        raise RuntimeError(f"Viscoplastic solve failed at friction angle {friction:g} degrees")

# %% tags=["active-ipynb"]
# if friction is not None:
#     solve_plastic_brick(mesh, stokes, material, friction)

# %% [markdown]
# ## Check flux and sample the shear bands
#
# Compare the top outflow to the prescribed side inflow. Two horizontal
# strain-rate transects also give the left and right shear-band angles
# when distinguishable peaks form.

# %%
def shear_band_angles(x, lower, upper):
    """Return left and right angles above horizontal, or NaN without a peak."""
    left = x < 2.0
    angles = []
    for side in (left, ~left):
        positions = []
        for profile in (lower, upper):
            peaks, _ = find_peaks(profile, height=1.0)
            peaks = peaks[side[peaks]]
            if peaks.size:
                positions.append(x[peaks[np.argmax(profile[peaks])]])
        if len(positions) < 2:
            angles.append(float("nan"))
        else:
            rise = PROFILE_HEIGHTS[1] - PROFILE_HEIGHTS[0]
            angles.append(float(np.degrees(np.arctan2(rise, abs(positions[1] - positions[0])))))
    return angles


def measure_brick(strain, projection, x, samples, top_flux, friction):
    projection.solve()
    lower, upper = np.split(np.asarray(uw.function.global_evaluate(strain.sym[0], samples)).ravel(), 2)
    left, right = shear_band_angles(x, lower, upper)
    metrics = {
        "friction_degrees": friction,
        "left_angle_degrees": left,
        "right_angle_degrees": right,
        "top_flux_nondimensional": float(top_flux.evaluate()),
    }
    return metrics, np.column_stack((x * HEIGHT_METRES / 1_000, lower * STRAIN_RATE, upper * STRAIN_RATE))

# %% tags=["active-ipynb"]
# metrics, profile = measure_brick(strain, projection, x, samples, top_flux, friction)
# metrics

# %% [markdown]
# ## Plot both strain-rate transects

# %% tags=["active-ipynb"]
# if uw.mpi.rank == 0:
#     import matplotlib.pyplot as plt
#
#     fig, ax = plt.subplots()
#     ax.plot(profile[:, 0], profile[:, 1], label="1 km above bottom")
#     ax.plot(profile[:, 0], profile[:, 2], "--", label="1.5 km above bottom")
#     ax.set(xlabel="Horizontal position (km)", ylabel="Strain-rate invariant (s⁻¹)")
#     ax.legend()
#     plt.show()

# %% [markdown]
# ## Reusable benchmark runner
#
# The script and numerical tests use these same stages. Each friction-angle
# variant starts again from a linear solve.

# %%
def solve_brick(resolution=32, friction_angles=(0, 5, 10, 15, 20, 25, 30), *, linear_only=False):
    """Yield metrics and the corresponding strain-rate profiles at each angle."""
    mesh, v, p, strain = make_brick_mesh(resolution)
    stokes = make_brick_solver(mesh, v, p)
    swarm, material = make_brick_materials(mesh)
    projection, x, samples, top_flux = make_brick_diagnostics(mesh, v, strain, stokes)
    for friction in (None,) if linear_only else friction_angles:
        solve_linear_brick(stokes, material)
        if not linear_only:
            solve_plastic_brick(mesh, stokes, material, friction)
        yield measure_brick(strain, projection, x, samples, top_flux, friction)

# %% [markdown]
# ## Command-line entry point

# %%
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=32, help="Elements along height")
    parser.add_argument("--friction", type=float, nargs="+", help="Attempt a nonlinear run at these angles")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    args = parser.parse_args()
    if args.resolution < 16:
        parser.error("resolution must be at least 16 to sample the brick")
    if args.friction and any(not 0 <= angle <= 30 for angle in args.friction):
        parser.error("friction angles must be in [0, 30]")

    if uw.mpi.rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for metrics, profile in solve_brick(
        args.resolution, args.friction, linear_only=args.friction is None
    ):
        if uw.mpi.rank == 0:
            friction = metrics["friction_degrees"]
            print(metrics)
            rows.append(metrics)
            profile_name = "profile-linear.csv" if friction is None else f"profile-{friction:g}.csv"
            np.savetxt(
                args.output / profile_name,
                profile,
                delimiter=",",
                header="x_km,strain_rate_at_1km_s^-1,strain_rate_at_1.5km_s^-1",
                comments="",
            )
    if uw.mpi.rank == 0:
        with (args.output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

# %% tags=["active-py"]
if __name__ == "__main__":
    main()
