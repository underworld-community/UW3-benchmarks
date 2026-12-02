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

# # Rotating cosine hill
#
# Advect a cosine hill through solid-body rotation. Compare the transported
# profile with the exact hill after a quarter turn.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Model and numerical setup

# +
"""Transport an off-centre cosine hill in a rigidly rotating velocity field."""

import argparse
from pathlib import Path

import numpy as np


def hill(x, y, time=0.0):
    """Exact rigid rotation of the initial hill in the zero-diffusivity limit."""
    c, s = np.cos(time), np.sin(time)
    xi, eta = (c * x + s * y - 1 / 6) / 0.2, (-s * x + c * y - 1 / 6) / 0.2
    values = 0.25 * (1 + np.cos(np.pi * xi)) * (1 + np.cos(np.pi * eta))
    return np.where(xi**2 + eta**2 <= 1, values, 0.0)


def solve(resolution=32, turns=1.0, max_dt=0.06, degree=2):
    """Return sample positions, numerical temperature, and pure-rotation reference."""
    import sympy
    import underworld3 as uw

    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(-0.5, -0.5), maxCoords=(0.5, 0.5), cellSize=1 / resolution, regular=False, qdegree=3,
    )
    x, y = mesh.X
    velocity = sympy.Matrix([[-y, x]])
    temperature = uw.discretisation.MeshVariable("T", mesh, 1, degree=degree)
    temperature.data[:, 0] = hill(*temperature.coords.T)

    transport = uw.systems.AdvDiffusionSLCN(mesh, u_Field=temperature, V_fn=velocity, theta=0.5)
    transport.constitutive_model = uw.constitutive_models.DiffusionModel
    transport.constitutive_model.Parameters.diffusivity = 1.0e-6
    for wall in ("Bottom", "Top", "Left", "Right"):
        transport.add_dirichlet_bc(0.0, wall)

    time = 2 * np.pi * turns
    nsteps = int(np.ceil(time / max_dt))
    for _ in range(nsteps):
        transport.solve(timestep=time / nsteps)

    grid = np.linspace(-0.495, 0.495, 100)
    x, y = np.meshgrid(grid, grid)
    points = np.column_stack((x.ravel(), y.ravel()))
    numerical = np.asarray(uw.function.global_evaluate(temperature.sym[0], points)).reshape(-1)
    reference = hill(*points.T, time=time)
    return points, numerical, reference
# -

# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# + tags=["active-ipynb"]
# resolution = 24
# turns = 0.25
# max_dt = 0.08
# -

# ## Run and inspect the benchmark

# + tags=["active-ipynb"]
# points, numerical, reference = solve(resolution=resolution, turns=turns, max_dt=max_dt)
# print(f'Maximum temperature error: {np.max(np.abs(numerical - reference)):.6g}')
# -

# ## Command-line entry point

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=32, help="Inverse of target mesh cell size")
    parser.add_argument("--turns", type=float, default=1)
    parser.add_argument("--max-dt", type=float, default=0.06)
    parser.add_argument("--degree", type=int, choices=(1, 2), default=2, help="Temperature interpolation degree")
    parser.add_argument("--output", type=Path, default=Path("rotating-cone.csv"))
    args = parser.parse_args()
    if args.resolution < 4 or not all(np.isfinite((args.turns, args.max_dt))) or min(args.turns, args.max_dt) <= 0:
        parser.error("Use resolution >= 4 and finite, positive turns and max-dt.")

    import underworld3 as uw

    points, numerical, reference = solve(args.resolution, args.turns, args.max_dt, args.degree)
    if uw.mpi.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.output, np.column_stack((points, numerical, reference)), delimiter=",",
            header="x,y,temperature_underworld3,temperature_rigid_rotation", comments="",
        )
        l2_error = np.linalg.norm(numerical - reference) / np.linalg.norm(reference)
        print(f"Turns: {args.turns:g}; relative L2 error against pure rotation: {l2_error:.4g}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
