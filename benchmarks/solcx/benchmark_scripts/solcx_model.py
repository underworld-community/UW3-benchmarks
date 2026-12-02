# # SolCx Stokes benchmark
#
# Test how well the Stokes solver resolves the velocity and pressure fields
# across a sharp lateral viscosity jump. See the [case README](../README.md)
# for the published setup and numerical checks.

# +
import math
from pathlib import Path
from runpy import run_path

import sympy
import underworld3 as uw
# -

# + tags=["active-ipynb"]
# for directory in (
#     Path.cwd(),
#     Path("benchmark_scripts"),
#     Path("benchmarks/solcx/benchmark_scripts"),
# ):
#     script = directory / "solcx_model.py"
#     if script.is_file():
#         __file__ = str(script.resolve())
#         break
# else:
#     raise FileNotFoundError("Open this notebook from the script, case, or repository directory.")
# -

# ## Benchmark inputs
#
# The notebook starts with the original 64-by-64 mesh. Use `"8,16,32,64"`
# for a refinement study. Each mesh must place the viscosity jump on cell
# edges. The default forcing has one vertical half-wave in the unit square.

# +
default_resolutions = "64"
refinement_resolutions = "8,16,32,64"
iterative = False
show_plot = False  # Show the optional field views when running on one rank.

case_dir = Path(__file__).resolve().parents[1]
figure_path = case_dir / "output" / "figures" / "refinement.png"
# -

# + tags=["active-py"]
csv_path = None
if __name__ == "__main__":
    import argparse

    legacy = globals().get("legacy", False)
    parser = argparse.ArgumentParser(description="Verify SolCx Stokes flow.")
    parser.add_argument("--resolution", type=int, nargs="+")
    parser.add_argument("--iterative", action="store_true", default=iterative,
                        help="Use the parallel solver configuration on one rank too")
    parser.add_argument("--show-plot", action="store_true", default=show_plot)
    parser.add_argument("--output", type=Path, help="Optional CSV export of error norms")
    parser.add_argument("--figure", type=Path, default=None if legacy else figure_path)
    # Leave PETSc-style -uw_* options for uw.Params.
    args, _ = parser.parse_known_args()
    if not legacy:
        default_resolutions = refinement_resolutions
    if args.resolution is not None:
        default_resolutions = ",".join(str(value) for value in args.resolution)
    iterative, show_plot = args.iterative, args.show_plot
    csv_path, figure_path = args.output, args.figure
# -

# +
params = uw.Params(
    uw_resolutions=default_resolutions,
    uw_eta_left=1.0,
    uw_eta_right=1.0e6,
    uw_interface=0.5,
    uw_vertical_mode=1,
    uw_iterative=iterative,
    uw_show_plot=show_plot,
)
resolutions = tuple(int(value) for value in params.uw_resolutions.split(","))
eta_left, eta_right = params.uw_eta_left, params.uw_eta_right
interface, vertical_mode = params.uw_interface, params.uw_vertical_mode
iterative, show_plot = params.uw_iterative, params.uw_show_plot
# -

# ## Create the mesh
#
# Use a structured quad mesh on the unit square. Aligning the viscosity
# jump with cell edges keeps each element within a single material.

# +
if not 0 < interface < 1 or not resolutions or any(
    resolution < 4
    or not math.isclose(
        resolution * interface, round(resolution * interface), rel_tol=0, abs_tol=1.0e-12,
    )
    for resolution in resolutions
):
    raise ValueError(
        "Use at least four cells per side and place the viscosity jump on a cell edge."
    )

meshes = [
    uw.meshing.StructuredQuadBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
        elementRes=(resolution, resolution), qdegree=3,
    )
    for resolution in resolutions
]
# -

# ## Add the velocity and pressure fields
#
# Use quadratic velocity and continuous linear pressure. The pressure space
# smooths a sharp pressure jump over the elements next to the interface.

# +
velocities = [uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2) for mesh in meshes]
pressures = [uw.discretisation.MeshVariable("P", mesh, 1, degree=1) for mesh in meshes]
# -

# ## Create the Stokes systems

# +
systems = [
    uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    for mesh, velocity, pressure in zip(meshes, velocities, pressures)
]
for stokes in systems:
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
# -

# ## Set the body force
#
# The unit square is driven vertically by $\cos(\pi x)\sin(n\pi y)$.
# Underworld3's built-in SolCx solution supplies the forcing, viscosity,
# and analytical fields with the same sign convention.

# +
references = [
    uw.analytic.SolCx(mesh, eta_A=eta_left, eta_B=eta_right, x_c=interface, n=vertical_mode)
    for mesh in meshes
]
for stokes, reference in zip(systems, references):
    stokes.bodyforce = reference.fn_bodyforce
# -

# ## Set the viscosity
#
# The right half is a million times more viscous than the left half at the
# default settings. Use reciprocal viscosity in the pressure preconditioner.

# +
for stokes, reference in zip(systems, references):
    stokes.constitutive_model.Parameters.shear_viscosity_0 = reference.fn_viscosity
    stokes.saddle_preconditioner = 1.0 / reference.fn_viscosity
# -

# ## Apply free-slip boundary conditions
#
# Free slip constrains the normal velocity on all four walls and leaves the
# tangential velocity free. Pressure is determined up to a constant.

# +
for stokes, reference in zip(systems, references):
    reference.apply_boundary_conditions(stokes)
# -

# ## Configure and solve the Stokes systems
#
# Use LU on one rank. The iterative configuration uses tighter tolerances
# to resolve pressure errors in the high-viscosity layer.

# +
for stokes in systems:
    stokes.petsc_options["snes_rtol"] = 1.0e-6
    stokes.petsc_options["ksp_rtol"] = 1.0e-6
    stokes.petsc_options["snes_max_it"] = 100
    if uw.mpi.size == 1 and not iterative:
        stokes.petsc_options["pc_type"] = "lu"
    else:
        stokes.tolerance = 1.0e-10
        stokes.petsc_options["ksp_rtol"] = 1.0e-10
        stokes.petsc_options["ksp_atol"] = 1.0e-14
        stokes.petsc_options["fieldsplit_pressure_ksp_rtol"] = 1.0e-11
        stokes.petsc_options["fieldsplit_velocity_ksp_rtol"] = 1.0e-11
# -

# +
for resolution, stokes in zip(resolutions, systems):
    stokes.solve()
    reason = stokes.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(
            f"SolCx did not converge at resolution {resolution} (PETSc reason {reason})."
        )
# -

# ## Compare velocity and pressure with the analytical solution
#
# Integrate relative L₂ errors over the whole domain. Subtract each pressure
# field's own domain mean before comparing them. The unit square has area one.

# +
rows = []
for resolution, mesh, velocity, pressure, reference in zip(
    resolutions, meshes, velocities, pressures, references
):
    numerical_pressure = pressure.sym[0]
    analytical_pressure = reference.fn_pressure
    numerical_pressure -= uw.maths.Integral(mesh, numerical_pressure).evaluate()
    analytical_pressure -= uw.maths.Integral(mesh, analytical_pressure).evaluate()
    velocity_error = reference.error("velocity", velocity, norm="integral")
    pressure_error = uw.maths.L2_norm(numerical_pressure, analytical_pressure, mesh)
    pressure_error /= uw.maths.L2_norm(sympy.S.Zero, analytical_pressure, mesh)
    rows.append({
        "resolution": resolution,
        "cell_size": 1.0 / resolution,
        "velocity_relative_l2": float(velocity_error),
        "pressure_relative_l2": float(pressure_error),
    })
    if uw.mpi.rank == 0:
        print(f"{resolution:>3} x {resolution:<3} velocity relative L2 = {velocity_error:.6g}, "
              f"pressure relative L2 = {pressure_error:.6g}")

# Make the finest mesh and fields easy to inspect after a refinement run.
finest = resolutions.index(max(resolutions))
mesh, velocity, pressure = meshes[finest], velocities[finest], pressures[finest]
stokes, reference = systems[finest], references[finest]
# -

# ## Visualise the forcing, pressure, and velocity
#
# The optional serial field views show the vertical body force and, separately,
# the velocity arrows overlaid on pressure. Both use the finest mesh.

# +
if show_plot and uw.mpi.size == 1:
    from underworld3 import visualisation as vis

    vis.plot_scalar(
        mesh, reference.fn_bodyforce[1], scalar_name="Vertical body force", cmap="coolwarm",
    )
    vis.plot_vector(
        mesh, velocity, vector_name="Velocity", scalar=pressure, scalar_name="Pressure",
        cmap="coolwarm", show_arrows=True, vfreq=8, vmag=15.0,
    )
# -

# ## Plot the error norms and export the results

# +
if uw.mpi.rank == 0 and figure_path is not None:
    plot_errors = run_path(str(case_dir / "postprocessing" / "solcx_plot.py"))["plot_errors"]
    plot_errors(rows, figure_path)
# -

# + tags=["active-ipynb"]
# from IPython.display import Image, display
#
# if uw.mpi.rank == 0:
#     display(Image(filename=str(figure_path)))
# -

# + tags=["active-py"]
if uw.mpi.rank == 0 and csv_path is not None:
    import csv

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
# -
