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

# # Spiegelman notch localization
#
# Inspect the linear verification stage of compression on a conforming notch
# mesh. Compare boundary fluxes and inspect the centerline strain-rate profile.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Notebook location
#
# Start the notebook from the script directory, the case directory, or the repository root.

# + tags=["active-ipynb"]
# from pathlib import Path
#
# notebook_path = Path.cwd() / 'notch_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmark_scripts/notch_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmarks/spiegelman_notch/benchmark_scripts/notch_model.py'
# notebook_path = notebook_path.resolve(strict=True)
# __file__ = str(notebook_path)
# -

# ## Model and numerical setup

# +
"""Spiegelman notch localization on a conforming two-layer mesh."""

import argparse
import csv
from enum import Enum
from pathlib import Path
from runpy import run_path

import numpy as np
import sympy
import underworld3 as uw

MESH_FILE = Path(__file__).resolve().with_name("notch_mesh.py")
mesh_setup = run_path(str(MESH_FILE))
MESH_SIZES = mesh_setup["MESH_SIZES"]
write_notch_mesh = mesh_setup["write_notch_mesh"]

DEPTH_METRES = 10_000.0
GRAVITY = 9.81
DENSITY = 2700.0
BOTTOM_VISCOSITY = 1e21
TOP_VISCOSITY_RATIO = 1000.0


class Boundaries(Enum):
    Left = 1
    Right = 2
    Bottom = 3
    Top = 4
    InnerBoundary = 5


def solve_notch(output, level=2, final_stage="linear"):
    """Yield physical diagnostics and a vertical centerline profile for each stage."""
    mesh_path = output / f"notch-mesh-{level}.msh"
    if uw.mpi.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        write_notch_mesh(mesh_path, level)
    uw.mpi.barrier()

    mesh = uw.discretisation.Mesh(
        str(mesh_path), simplex=True, qdegree=3, markVertices=False,
        useRegions=True, useMultipleTags=True, boundaries=Boundaries,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    strain = uw.discretisation.MeshVariable("SR", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel

    units = uw.units
    side_speed = float((0.0025 * units.meter / units.year).to("meter/second").magnitude)
    strain_scale = side_speed / DEPTH_METRES
    stress_scale = BOTTOM_VISCOSITY * strain_scale
    lithostatic_scale = DENSITY * GRAVITY * DEPTH_METRES / stress_scale
    stokes.bodyforce = sympy.Matrix([0, -lithostatic_scale])
    stokes.add_dirichlet_bc((None, 0.0), "Bottom")
    stokes.add_dirichlet_bc((1.0, 0.0), "Left")
    stokes.add_dirichlet_bc((-1.0, 0.0), "Right")
    stokes.tolerance = 1e-12
    stokes.petsc_options["snes_max_it"] = 500
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"

    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_degree=1)
    swarm.populate(fill_param=0)
    cells = mesh.get_closest_local_cells(swarm.coords)
    lower = np.array([mesh.dm.getLabelValue("Weak", int(cell)) == 100 for cell in cells], dtype=bool)
    upper = np.array([mesh.dm.getLabelValue("Strong", int(cell)) == 101 for cell in cells], dtype=bool)
    if uw.mpi.comm.allreduce(int(np.count_nonzero(lower == upper))):
        raise RuntimeError("Expected every particle to belong to exactly one Gmsh material region")
    with swarm.access(material):
        material.data[:, 0] = np.where(lower, 0, 1)

    dof_locations = np.array([[1.0, -0.9], [1.0, -0.3]])
    depth = np.linspace(1e-5, 1 - 1e-5, 201)
    centerline = np.column_stack([np.zeros_like(depth), -depth])
    lithostatic = -lithostatic_scale * mesh.X[1]
    cohesion = 100e6 / stress_scale
    friction = np.deg2rad(30)
    tau_lithostatic = cohesion * np.cos(friction) + lithostatic * np.sin(friction)
    yield_stresses = {
        "linear": None,
        "von-mises": cohesion,
        "depth-dependent": tau_lithostatic,
        "drucker-prager": tau_lithostatic + pressure.sym[0],
    }
    projection = uw.systems.Projection(mesh, strain)
    projection.uw_function = stokes.Unknowns.Einv2
    projection.smoothing = 1e-3
    top_flux = uw.maths.BdIntegral(mesh, velocity.sym[1], "Top")
    params = stokes.constitutive_model.Parameters
    for stage, yield_stress in yield_stresses.items():
        if yield_stress is None:
            upper_viscosity = TOP_VISCOSITY_RATIO
        else:
            plastic_viscosity = yield_stress / (2 * (stokes.Unknowns.Einv2 + 1e-18))
            upper_viscosity = 1 / (1 / TOP_VISCOSITY_RATIO + 1 / plastic_viscosity)
        viscosity = material.createMask([1.0, upper_viscosity])
        params.shear_viscosity_0 = viscosity
        stokes.solve(zero_init_guess=yield_stress is None)
        if not stokes.has_solution:
            raise RuntimeError(f"Stokes solve failed in the {stage} stage")
        projection.solve()
        profile = np.column_stack((
            depth * DEPTH_METRES / 1_000,
            np.asarray(uw.function.global_evaluate(strain.sym[0], centerline)).ravel() * strain_scale,
            np.asarray(uw.function.global_evaluate(pressure.sym[0], centerline)).ravel() * stress_scale / 1e6,
        ))
        viscosity_samples = np.asarray(uw.function.global_evaluate(viscosity, dof_locations)).ravel()
        metrics = {
            "stage": stage,
            "top_flux_nondimensional": float(top_flux.evaluate()),
            "lower_viscosity_pa_s": float(viscosity_samples[0]) * BOTTOM_VISCOSITY,
            "upper_viscosity_pa_s": float(viscosity_samples[1]) * BOTTOM_VISCOSITY,
        }
        yield metrics, profile
        if stage == final_stage:
            break
# -

# ## Benchmark inputs
#
# Edit these values and rerun the following cells to try another configuration.

# + tags=["active-ipynb"]
# mesh_level = 1
# final_stage = 'linear'
# output = Path(__file__).resolve().parents[1] / 'output' / 'notch_notebook'
# -

# ## Run and inspect the benchmark

# + tags=["active-ipynb"]
# results = list(solve_notch(output, level=mesh_level, final_stage=final_stage))
# metrics, profile = results[-1]
# metrics
# -

# ## Command-line entry point

# +
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=MESH_SIZES, default=2)
    parser.add_argument(
        "--stage", choices=("linear", "von-mises", "depth-dependent", "drucker-prager"),
        default="linear", help="Final rheology stage to attempt",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    args = parser.parse_args()

    for metrics, profile in solve_notch(args.output, args.level, args.stage):
        if uw.mpi.rank == 0:
            stage = metrics["stage"]
            print(metrics)
            np.savetxt(
                args.output / f"profile-{stage}.csv", profile, delimiter=",",
                header="depth_km,strain_rate_s^-1,pressure_mpa", comments="",
            )
            with (args.output / f"metrics-{stage}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=metrics)
                writer.writeheader()
                writer.writerow(metrics)
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
