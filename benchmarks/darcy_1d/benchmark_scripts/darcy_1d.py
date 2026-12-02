# ---
# jupyter:
#   jupytext:
#     formats: py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Two-layer Darcy flow
#
# Verify steady pressure and vertical Darcy flux across a sharp permeability
# jump. The box is two-dimensional, but the exact solution depends only on
# height. See the [case README](../README.md) for the reference and tolerances.

# +
from pathlib import Path
from runpy import run_path

import numpy as np
import sympy
import underworld3 as uw
# -

# + tags=["active-ipynb"]
# # Locate the case when running from the script directory, case, or repository root.
# for directory in (Path.cwd(), Path("benchmark_scripts"), Path("benchmarks/darcy_1d/benchmark_scripts")):
#     script = directory / "darcy_1d.py"
#     if script.is_file():
#         __file__ = str(script.resolve())
#         break
# else:
#     raise FileNotFoundError("Open the notebook from the script, case, or repository directory.")
# -

# ## Choose the benchmark inputs
#
# The default run is pressure-driven. Resolution is the number of cells per
# side for quads and the inverse target cell size for triangles.
# Choose `swarm` to represent the same two layers with particle indices.

# +
resolution = 20
mesh_type = "simplex"
permeability_field = "piecewise"
gravity = 0.0
show_plot = False  # Show the optional PyVista views on one rank.

left, right = -1.0, 0.0
bottom, top = -1.0, 0.0
interface = -0.25
k_lower, k_upper = 1.0e-4, 1.0
pressure_drop = 0.5  # Pressure is zero at the top.
# -

# + tags=["active-py"]
case_dir = Path(__file__).resolve().parents[1]
figure_path = case_dir / "output" / "figures" / "darcy_profile.svg"
csv_path = None
if __name__ == "__main__":
    import argparse
    import math

    legacy = globals().get("legacy", False)
    parser = argparse.ArgumentParser(description="Verify steady two-layer Darcy flow.")
    parser.add_argument("--resolution", type=int, default=resolution)
    parser.add_argument("--mesh", choices=("simplex", "quad"), default=mesh_type)
    parser.add_argument("--permeability", choices=("piecewise", "swarm"), default=permeability_field)
    parser.add_argument("--gravity", type=float, default=gravity)
    parser.add_argument("--show-plot", action="store_true", default=show_plot)
    parser.add_argument("--output", type=Path, default=Path("darcy-profile.csv") if legacy else None,
                        help="Optional CSV export of the centerline profile")
    parser.add_argument("--figure", type=Path, default=None if legacy else figure_path)
    args = parser.parse_args()
    if args.resolution < 4:
        parser.error("--resolution must be at least 4")
    if not math.isfinite(args.gravity):
        parser.error("--gravity must be finite")
    resolution, mesh_type = args.resolution, args.mesh
    permeability_field, gravity = args.permeability, args.gravity
    show_plot, csv_path, figure_path = args.show_plot, args.output, args.figure
# -

# ## Set up the mesh and solution fields
#
# Use quadratic pressure and linear flux. At the default resolution, the quad
# mesh places the permeability interface on element edges.

# +
bounds = {"minCoords": (left, bottom), "maxCoords": (right, top), "qdegree": 2}
if mesh_type == "quad":
    mesh = uw.meshing.StructuredQuadBox(elementRes=(resolution, resolution), **bounds)
else:
    mesh = uw.meshing.UnstructuredSimplexBox(cellSize=1.0 / resolution, regular=False, **bounds)

pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
# -

# +
if show_plot and uw.mpi.size == 1:
    import pyvista as pv
    from underworld3 import visualisation as vis

    plotter = pv.Plotter()
    plotter.add_mesh(vis.mesh_to_pv_mesh(mesh), show_edges=True)
    plotter.show(cpos="xy")
# -

# ## Set up the Darcy solver

# +
darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy.petsc_options.delValue("ksp_monitor")
darcy.petsc_options["snes_rtol"] = 1.0e-6
# -

# ## Set the permeability of each layer
#
# Index 0 denotes the lower layer and index 1 the upper layer. The piecewise
# expression represents the jump directly in the vertical coordinate.

# +
if permeability_field == "swarm":
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_continuous=False)
    swarm.populate(fill_param=2)
    with swarm.access(material):
        material.data[:, 0] = (swarm.data[:, 1] >= interface).astype(int)
    permeability = k_lower * material.sym[0] + k_upper * material.sym[1]
else:
    permeability = sympy.Piecewise((k_lower, mesh.X[1] < interface), (k_upper, True))
# -

# ## Apply the forcing and boundary conditions
#
# Darcy flux is $\mathbf{q}=-k(\nabla p-\mathbf{s})$, with
# $\mathbf{s}=(0,-g)$. The volumetric source is zero. Prescribe the pressure
# on the top and bottom. The sides use the natural zero-normal-flux condition.
# Constrain the horizontal component of the projected flux on those sides too.

# +
darcy.constitutive_model.Parameters.permeability = permeability
darcy.constitutive_model.Parameters.s = sympy.Matrix([[0, -gravity]])
darcy.f = 0.0
darcy.add_dirichlet_bc(0.0, "Top")
darcy.add_dirichlet_bc(pressure_drop, "Bottom")

# Match the upstream regression's projection tolerance and smoothing, and
# retain this benchmark's side constraints on the projected velocity.
darcy._v_projector.petsc_options["snes_rtol"] = 1.0e-6
darcy._v_projector.smoothing = 1.0e-6
darcy._v_projector.add_dirichlet_bc((0.0, None), "Left")
darcy._v_projector.add_dirichlet_bc((0.0, None), "Right")
# -

# ## Solve

# +
darcy.solve()
# -

# ## Inspect pressure and flow in two dimensions
#
# The optional serial view colours the mesh by pressure and shows the
# projected flow as streamlines and arrows.

# +
if show_plot and uw.mpi.size == 1:
    pvmesh = vis.mesh_to_pv_mesh(mesh)
    pvmesh.point_data["Pressure"] = vis.scalar_fn_to_pv_points(pvmesh, pressure.sym[0])
    pvmesh.point_data["Darcy flux"] = vis.vector_fn_to_pv_points(pvmesh, velocity.sym)
    seeds = pv.PolyData(pvmesh.cell_centers().points[::3])
    streamlines = pvmesh.streamlines_from_source(
        seeds, vectors="Darcy flux", integration_direction="both",
        max_steps=1000, initial_step_length=0.001, max_step_length=0.01,
    )

    plotter = pv.Plotter()
    plotter.add_mesh(pvmesh, scalars="Pressure", cmap="coolwarm", show_edges=True)
    plotter.add_mesh(streamlines, color="black")
    plotter.add_arrows(pvmesh.points, pvmesh.point_data["Darcy flux"], mag=0.005)
    plotter.show(cpos="xy")
# -

# ## Sample the numerical solution along the centerline
#
# Stay one percent of the domain height inside each boundary. Global
# evaluation works when the sample line crosses MPI partition boundaries.

# +
margin = 0.01 * (top - bottom)
y_coords = np.linspace(bottom + margin, top - margin, 100)
x_coords = np.full_like(y_coords, 0.5 * (left + right))
sample_points = np.column_stack((x_coords, y_coords))

numerical_pressure = np.asarray(
    uw.function.global_evaluate(pressure.sym[0], sample_points)
).reshape(-1)
numerical_flux = np.asarray(
    uw.function.global_evaluate(velocity.sym[1], sample_points)
).reshape(-1)
# -

# ## Obtain the analytical reference
#
# Pressure and normal flux are continuous at the interface. The flux is
# constant through the column, and the pressure slope is constant within each
# layer. Use the same gravity in the analytical and numerical models.

# +
reference = uw.analytic.TwoLayerDarcy(
    mesh, k_lower=k_lower, k_upper=k_upper, interface=interface,
    pressure_drop=pressure_drop, gravity=gravity, bottom=bottom, top=top,
)
exact_pressure = np.asarray(reference.evaluate("solution", sample_points)).reshape(-1)
exact_flux = np.full_like(y_coords, float(reference.flux))
# -

# ## Compare pressure and vertical flux
#
# The pressure comparison uses an absolute tolerance of 0.01 on the default
# mesh. The tests check projected flux separately on an interface-aligned quad
# mesh, away from the boundaries and the permeability jump.

# +
profile = np.column_stack((y_coords, numerical_pressure, exact_pressure, numerical_flux, exact_flux))
max_pressure_error = float(np.max(np.abs(numerical_pressure - exact_pressure)))
if uw.mpi.rank == 0:
    print(f"Maximum pressure error: {max_pressure_error:.6g}")
if max_pressure_error > 1.0e-2 or not np.isfinite(max_pressure_error):
    raise RuntimeError(f"Centerline pressure error {max_pressure_error:.6g} exceeds tolerance 0.01.")
# -

# ## Plot the comparison
#
# Save the pressure and flux comparison locally. The Python entry point can
# also export the sampled profiles as CSV.

# + tags=["active-ipynb"]
# from IPython.display import SVG, display
#
# case_dir = Path(__file__).resolve().parents[1]
# figure_path = case_dir / "output" / "figures" / "darcy_profile.svg"
# -

# +
if uw.mpi.rank == 0 and figure_path is not None:
    plot_profile = run_path(str(case_dir / "postprocessing" / "plot_darcy_1d.py"))["plot_profile"]
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plot_profile(profile, figure_path, interface=interface)
# -

# + tags=["active-ipynb"]
# if uw.mpi.rank == 0:
#     display(SVG(filename=str(figure_path)))
# -

# + tags=["active-py"]
if uw.mpi.rank == 0 and csv_path is not None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        csv_path, profile, delimiter=",", comments="",
        header="y,pressure,exact_pressure,vertical_flux,exact_vertical_flux",
    )
# -
