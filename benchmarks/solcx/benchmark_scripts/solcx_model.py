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

# # SolCx Stokes benchmark
#
# Compare the velocity and pressure fields across the lateral viscosity jump
# with the analytical SolCx solution. Use even mesh resolutions so the mesh
# aligns with the interface.
#
# See the [case README](../README.md) for the reference and validation scope.

# ## Notebook location
#
# Run from the script directory, case directory, or repository root.

# + tags=["active-ipynb"]
# from pathlib import Path
#
# notebook_path = Path.cwd() / 'solcx_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmark_scripts/solcx_model.py'
# if not notebook_path.is_file():
#     notebook_path = Path.cwd() / 'benchmarks/solcx/benchmark_scripts/solcx_model.py'
# notebook_path = notebook_path.resolve(strict=True)
# __file__ = str(notebook_path)
# -

# ## Imports and diagnostic values

# +
"""SolCx: free-slip Stokes flow with a sharp viscosity jump."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from runpy import run_path
import tomllib

import sympy
import underworld3 as uw


CASE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SolCxErrors:
    resolution: int
    cell_size: float
    velocity_relative_l2: float
    pressure_relative_l2: float
# -

# ## Benchmark inputs
#
# Use even resolutions to align the mesh with the interface. Change the
# number of cells or try the iterative solver used by the parallel run.

# + tags=["active-ipynb"]
# resolutions = (8, 16)
# iterative = False
# -

# ## Mesh, velocity, and pressure
#
# The mesh is a unit square. Velocity is Q2 and pressure is continuous Q1.

# +
def build_fields(resolution: int):
    """Build the structured mesh and the velocity and pressure fields."""
    if resolution < 4 or resolution % 2:
        raise ValueError("Use an even resolution of at least 4 to align the mesh with x=0.5.")

    mesh = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
        elementRes=(resolution, resolution),
        qdegree=3,
    )
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    return mesh, velocity, pressure
# -

# + tags=["active-ipynb"]
# fields = [build_fields(resolution) for resolution in resolutions]
# mesh, velocity, pressure = fields[0]
# mesh
# -

# ## Viscosity, buoyancy, and free-slip walls
#
# SolCx prescribes a sharp viscosity jump at $x=0.5$ and a sinusoidal
# vertical body force. The analytical solution gives the free-slip conditions.

# +
def configure_stokes(mesh, velocity, pressure, *, iterative: bool = False):
    """Set the SolCx forcing, constitutive law, boundary conditions, and solver."""
    exact = uw.analytic.SolCx(mesh, eta_A=1.0, eta_B=1.0e6, x_c=0.5, n=1)
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = exact.fn_viscosity
    stokes.bodyforce = exact.fn_bodyforce
    exact.apply_boundary_conditions(stokes)
    stokes.saddle_preconditioner = 1.0 / exact.fn_viscosity
    stokes.petsc_options["snes_rtol"] = 1.0e-6
    stokes.petsc_options["ksp_rtol"] = 1.0e-6
    stokes.petsc_options["snes_max_it"] = 100
    if uw.mpi.size == 1 and not iterative:
        stokes.petsc_options["pc_type"] = "lu"
    else:
        # The iterative solve at the original 1e-6 tolerances reproduced the
        # velocity but under-resolved pressure in the high-viscosity layer.
        stokes.tolerance = 1e-10
        stokes.petsc_options["ksp_rtol"] = 1e-10
        stokes.petsc_options["ksp_atol"] = 1e-14
        stokes.petsc_options["fieldsplit_pressure_ksp_rtol"] = 1e-11
        stokes.petsc_options["fieldsplit_velocity_ksp_rtol"] = 1e-11
    return stokes, exact
# -

# + tags=["active-ipynb"]
# systems = [configure_stokes(*case_fields, iterative=iterative) for case_fields in fields]
# stokes, exact = systems[0]
# exact.fn_viscosity, stokes.bodyforce
# -

# ## Solve the Stokes equations

# +
def solve_stokes(stokes) -> None:
    """Solve and check the PETSc convergence reason."""
    stokes.solve()
    reason = stokes.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(f"SolCx Stokes solve did not converge (PETSc SNES reason {reason}).")
# -

# + tags=["active-ipynb"]
# for system, _ in systems:
#     solve_stokes(system)
# -

# ## Check the analytical solution
#
# Compare velocity and mean-adjusted pressure over the entire domain.

# +
def measure_errors(resolution: int, mesh, velocity, pressure, exact) -> SolCxErrors:
    """Compute the global relative velocity and pressure errors."""
    # Pressure is defined up to a constant. Remove each field's domain mean
    # before integrating its error. The unit square has area one.
    numerical_pressure = pressure.sym[0]
    reference_pressure = exact.fn_pressure
    numerical_pressure -= uw.maths.Integral(mesh, numerical_pressure).evaluate()
    reference_pressure -= uw.maths.Integral(mesh, reference_pressure).evaluate()
    pressure_error = (
        uw.maths.L2_norm(numerical_pressure, reference_pressure, mesh)
        / uw.maths.L2_norm(sympy.S.Zero, reference_pressure, mesh)
    )
    return SolCxErrors(
        resolution,
        1.0 / resolution,
        exact.error("velocity", velocity, norm="integral"),
        float(pressure_error),
    )
# -

# + tags=["active-ipynb"]
# errors = [
#     measure_errors(resolution, *case_fields, solution)
#     for resolution, case_fields, (_, solution) in zip(resolutions, fields, systems)
# ]
# errors
# -

# ## Comparison figure

# + tags=["active-ipynb"]
# from IPython.display import Image, display
#
# figure = CASE / 'output' / 'figures' / 'refinement.png'
# plot_errors = run_path(str(CASE / 'postprocessing' / 'solcx_plot.py'))['plot_errors']
# plot_errors([asdict(error) for error in errors], figure)
# display(Image(filename=str(figure)))
# -

# The CLI and tests use the same steps as the notebook.

# +
def solve(resolution: int, *, iterative: bool = False) -> SolCxErrors:
    """Solve on an interface-aligned mesh and return global error norms."""
    mesh, velocity, pressure = build_fields(resolution)
    stokes, exact = configure_stokes(mesh, velocity, pressure, iterative=iterative)
    solve_stokes(stokes)
    return measure_errors(resolution, mesh, velocity, pressure, exact)
# -

# ## Command-line entry point

# +
def main(*, legacy=False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=None if legacy else CASE / "model_inputs" / "solcx.toml")
    parser.add_argument("--resolution", type=int, nargs="+")
    parser.add_argument("--output", type=Path, help="Optional CSV path for the error metrics")
    parser.add_argument("--figure", type=Path, default=None if legacy else
                        CASE / "output" / "figures" / "refinement.png")
    parser.add_argument("--iterative", action="store_true", help="Use the MPI solver on one rank too")
    args = parser.parse_args()
    resolutions = args.resolution
    if resolutions is None:
        try:
            if args.inputs is None:
                resolutions = [64]
            else:
                with args.inputs.open("rb") as stream:
                    resolutions = tomllib.load(stream)["resolutions"]
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Cannot read resolutions from {args.inputs}: {exc}")
    if not isinstance(resolutions, list) or not resolutions or any(
        type(value) is not int or value < 4 or value % 2 for value in resolutions
    ):
        parser.error("--resolution values must be even integers of at least 4.")

    results = [solve(resolution, iterative=args.iterative) for resolution in resolutions]
    if uw.mpi.rank == 0:
        for result in results:
            print(
                f"{result.resolution:>3} x {result.resolution:<3} "
                f"velocity relative L2 = {result.velocity_relative_l2:.6g}, "
                f"pressure relative L2 = {result.pressure_relative_l2:.6g}"
            )
        if args.output or args.figure:
            rows = [asdict(result) for result in results]
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if args.figure:
            plot_errors = run_path(str(CASE / "postprocessing" / "solcx_plot.py"))["plot_errors"]
            plot_errors(rows, args.figure)
            print(f"Wrote {args.figure}")
# -

# + tags=["active-py"]
if __name__ == "__main__":
    main()
# -
