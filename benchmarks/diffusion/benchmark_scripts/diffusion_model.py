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

# # Transient diffusion of a warm strip
#
# Compare a diffusing warm strip with the bounded-domain sine-series temperature solution.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Model and numerical setup

# +
"""Diffuse a warm horizontal strip between two fixed-temperature walls."""

import argparse
from pathlib import Path

import numpy as np
import underworld3 as uw


BACKGROUND = 0.5
EXCESS = 0.5
LOWER_EDGE = 0.4
UPPER_EDGE = 0.6


def exact_temperature(depth, time, diffusivity=1.0):
    """Sine series for the top-hat initial condition and fixed end values."""
    modes = np.pi * np.arange(1, 129)
    coefficients = (
        2 * EXCESS * (np.cos(modes * LOWER_EDGE) - np.cos(modes * UPPER_EDGE))
        / modes
        * np.exp(-diffusivity * modes**2 * time)
    )
    return BACKGROUND + np.sin(np.outer(depth, modes)) @ coefficients


def solve(resolution=64, *, final_time=0.005, steps=20):
    """Return depth, computed temperature, and exact temperature at final_time."""
    mesh = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
        elementRes=(resolution, resolution), qdegree=4,
    )
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=4)
    solver = uw.systems.Diffusion(mesh, temperature, order=1, theta=1.0)
    solver.constitutive_model = uw.constitutive_models.DiffusionModel
    solver.constitutive_model.Parameters.diffusivity = 1.0
    solver.add_dirichlet_bc(BACKGROUND, "Bottom")
    solver.add_dirichlet_bc(BACKGROUND, "Top")

    depth = temperature.coords[:, 1]
    # Float representations of the edges may lie infinitesimally on either
    # side on a fitted mesh. Choose the midpoint value at a jump consistently.
    on_edge = np.isclose(depth, LOWER_EDGE, rtol=0, atol=1e-12) | np.isclose(
        depth, UPPER_EDGE, rtol=0, atol=1e-12
    )
    bump = np.where(on_edge, EXCESS / 2, EXCESS * ((depth > LOWER_EDGE) & (depth < UPPER_EDGE)))
    temperature.array[...] = (BACKGROUND + bump).reshape(-1, 1, 1)

    for step in range(steps):
        solver.solve(timestep=final_time / steps, zero_init_guess=False)

    samples = np.linspace(0.01, 0.99, 99)
    points = np.column_stack((np.full_like(samples, 0.5), samples))
    numerical = np.asarray(
        uw.function.global_evaluate(temperature.sym[0], points)
    ).reshape(-1)
    return np.column_stack((samples, numerical, exact_temperature(samples, final_time)))
# -

# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# + tags=["active-ipynb"]
# resolution = 20
# final_time = 0.005
# steps = 20
# -

# ## Run and inspect the benchmark

# + tags=["active-ipynb"]
# profile = solve(resolution=resolution, final_time=final_time, steps=steps)
# print(f'Maximum temperature error: {np.max(np.abs(profile[:, 1] - profile[:, 2])):.6g}')
# -

# ## Command-line entry point

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--time", type=float, default=0.005)
    parser.add_argument("--output", type=Path, default=Path("diffusion-profile.csv"))
    args = parser.parse_args()
    if args.resolution < 4 or args.steps < 1 or not np.isfinite(args.time) or args.time <= 0:
        parser.error("Use a resolution of at least 4, a positive step count, and a finite positive time.")
    data = solve(args.resolution, final_time=args.time, steps=args.steps)
    if uw.mpi.rank == 0:
        np.savetxt(args.output, data, delimiter=",", header="y,temperature,exact_temperature", comments="")
        print(f"Maximum temperature error: {np.max(np.abs(data[:, 1] - data[:, 2])):.6g}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
