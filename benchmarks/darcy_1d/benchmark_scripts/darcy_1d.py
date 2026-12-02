# %% [markdown]
# ## Two-layer Darcy flow
#
# Verify steady pressure and vertical Darcy flux across a sharp permeability
# jump. The box is two-dimensional, but the exact solution depends only on
# height. See the [case README](../README.md) for the reference and tolerances.

# %%
from pathlib import Path
from runpy import run_path
import warnings

import numpy as np
import sympy
import underworld3 as uw

# %% [markdown]
# ### Choose the benchmark inputs
#
# The default run is pressure-driven. Resolution is the number of cells per
# side for quads and the inverse target cell size for triangles.
# Choose `swarm` to represent the same two layers with particle indices.

# %%
params = uw.Params(
    uw_resolution=uw.Param(
        20,
        type=uw.ParamType.INTEGER,
        description="Cells per side for quads or inverse target cell size for triangles.",
    ),
    uw_mesh=uw.Param(
        "simplex",
        type=uw.ParamType.STRING,
        description="Mesh type: simplex or quad.",
    ),
    uw_permeability=uw.Param(
        "piecewise",
        type=uw.ParamType.STRING,
        description="Permeability representation: piecewise in depth or swarm-based.",
    ),
    uw_gravity=uw.Param(
        0.0,
        type=uw.ParamType.FLOAT,
        description="Nondimensional gravity term in the vertical Darcy flux law.",
    ),
    uw_show_plot=uw.Param(
        False,
        type=uw.ParamType.BOOLEAN,
        description="Show the optional PyVista views when running on one MPI rank.",
    ),
    uw_left=uw.Param(
        -1.0,
        type=uw.ParamType.FLOAT,
        description="Horizontal coordinate of the left boundary.",
    ),
    uw_right=uw.Param(
        0.0,
        type=uw.ParamType.FLOAT,
        description="Horizontal coordinate of the right boundary.",
    ),
    uw_bottom=uw.Param(
        -1.0,
        type=uw.ParamType.FLOAT,
        description="Vertical coordinate of the bottom boundary.",
    ),
    uw_top=uw.Param(
        0.0,
        type=uw.ParamType.FLOAT,
        description="Vertical coordinate of the top boundary.",
    ),
    uw_interface=uw.Param(
        -0.25,
        type=uw.ParamType.FLOAT,
        description="Vertical coordinate of the permeability jump.",
    ),
    uw_k_lower=uw.Param(
        1.0e-4,
        type=uw.ParamType.FLOAT,
        description="Nondimensional permeability below the interface.",
    ),
    uw_k_upper=uw.Param(
        1.0,
        type=uw.ParamType.FLOAT,
        description="Nondimensional permeability above the interface.",
    ),
    uw_pressure_drop=uw.Param(
        0.5,
        type=uw.ParamType.FLOAT,
        description="Bottom pressure relative to the zero-pressure top boundary.",
    ),
)

# %%
case_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if case_dir.name == "benchmark_scripts":
    case_dir = case_dir.parent
elif (case_dir / "benchmarks/darcy_1d").is_dir():
    case_dir /= "benchmarks/darcy_1d"
figure_path = case_dir / "output" / "figures" / "darcy_profile.svg"

csv_path = None
if __name__ == "__main__" and "__file__" in globals():
    parse_options = run_path(str(case_dir / "darcy_cli.py"))["parse_options"]
    csv_path, figure_path = parse_options(params, figure_path, legacy=globals().get("legacy", False))

# %% [markdown]
# ### Validate Inputs
#
# Check the same settings whether they came from the notebook or the CLI.

# %%
if not isinstance(params.uw_resolution, (int, np.integer)) or params.uw_resolution < 4:
    raise ValueError("Resolution must be an integer of at least 4.")
if params.uw_mesh not in ("simplex", "quad"):
    raise ValueError("Mesh type must be simplex or quad.")
if params.uw_permeability not in ("piecewise", "swarm"):
    raise ValueError("Permeability representation must be piecewise or swarm.")
if not np.isfinite((
    params.uw_left, params.uw_right, params.uw_bottom, params.uw_top,
    params.uw_interface, params.uw_k_lower, params.uw_k_upper,
    params.uw_gravity, params.uw_pressure_drop,
)).all():
    raise ValueError("Domain bounds, interface, permeabilities, gravity, and pressure drop must be finite.")
if params.uw_left >= params.uw_right or params.uw_bottom >= params.uw_top:
    raise ValueError("Each lower domain bound must be smaller than its upper bound.")
if not params.uw_bottom < params.uw_interface < params.uw_top:
    raise ValueError("The interface must lie strictly between the bottom and top of the domain.")
if min(params.uw_k_lower, params.uw_k_upper) <= 0.0:
    raise ValueError("Both layer permeabilities must be positive.")

# %% [markdown]
# ### Create Mesh
#
# Set the named model as active before creating the mesh and fields.
# Use quadratic pressure and linear flux. At the default resolution, the quad
# mesh places the permeability interface on element edges.

# %%
model = uw.Model("darcy_1d")
model.set_as_default()

bounds = {
    "minCoords": (params.uw_left, params.uw_bottom),
    "maxCoords": (params.uw_right, params.uw_top),
    "qdegree": 2,
}
if params.uw_mesh == "quad":
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(params.uw_resolution, params.uw_resolution), **bounds,
    )
else:
    mesh = uw.meshing.UnstructuredSimplexBox(
        cellSize=1.0 / params.uw_resolution, regular=False, **bounds,
    )

pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)

# %%
if params.uw_show_plot and uw.mpi.size == 1:
    from underworld3 import visualisation as vis

    vis.plot_mesh(mesh)

# %% [markdown]
# ### Set up the Darcy solver

# %%
darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy.petsc_options.delValue("ksp_monitor")
darcy.petsc_options["snes_rtol"] = 1.0e-6

# %% [markdown]
# ### Set the permeability of each layer
#
# Index 0 denotes the lower layer and index 1 the upper layer. The piecewise
# expression represents the jump directly in the vertical coordinate.

# %%
if params.uw_permeability == "swarm":
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_continuous=False)
    swarm.populate(fill_param=2)
    material.array[:, 0, 0] = (swarm.coords[:, 1] >= params.uw_interface).astype(int)
    permeability = params.uw_k_lower * material.sym[0] + params.uw_k_upper * material.sym[1]
else:
    permeability = sympy.Piecewise(
        (params.uw_k_lower, mesh.X[1] < params.uw_interface), (params.uw_k_upper, True),
    )

# %% [markdown]
# ### Apply the forcing and boundary conditions
#
# Darcy flux is $\mathbf{q}=-k(\nabla p-\mathbf{s})$, with
# $\mathbf{s}=(0,-g)$. The volumetric source is zero. Prescribe the pressure
# on the top and bottom. The sides use the natural zero-normal-flux condition.
# Constrain the horizontal component of the projected flux on those sides too.

# %%
darcy.constitutive_model.Parameters.permeability = permeability
darcy.constitutive_model.Parameters.s = sympy.Matrix([[0, -params.uw_gravity]])
darcy.f = 0.0
darcy.add_dirichlet_bc(0.0, "Top")
darcy.add_dirichlet_bc(params.uw_pressure_drop, "Bottom")

# Match the upstream regression's projection tolerance and smoothing, and
# retain this benchmark's side constraints on the projected velocity.
darcy._v_projector.petsc_options["snes_rtol"] = 1.0e-6
darcy._v_projector.smoothing = 1.0e-6
darcy._v_projector.add_dirichlet_bc((0.0, None), "Left")
darcy._v_projector.add_dirichlet_bc((0.0, None), "Right")

# %% [markdown]
# ### Solve

# %%
darcy.solve()

# %% [markdown]
# ### Inspect pressure and flow in two dimensions
#
# The optional serial view colours the mesh by pressure. Arrows show the
# direction and relative magnitude of the projected Darcy flux.

# %%
if params.uw_show_plot and uw.mpi.size == 1:
    from underworld3 import visualisation as vis

    vis.plot_vector(
        mesh, velocity, vector_name="Darcy flux", scalar=pressure, scalar_name="Pressure",
        cmap="coolwarm", show_edges=True, show_arrows=True, vfreq=3, vmag=100.0,
    )

# %% [markdown]
# ### Sample the numerical solution along the centerline
#
# Stay one percent of the domain height inside each boundary. Global
# evaluation works when the sample line crosses MPI partition boundaries.

# %%
margin = 0.01 * (params.uw_top - params.uw_bottom)
y_coords = np.linspace(params.uw_bottom + margin, params.uw_top - margin, 100)
x_coords = np.full_like(y_coords, 0.5 * (params.uw_left + params.uw_right))
sample_points = np.column_stack((x_coords, y_coords))

numerical_pressure = np.asarray(
    uw.function.global_evaluate(pressure.sym[0], sample_points)
).reshape(-1)
numerical_flux = np.asarray(
    uw.function.global_evaluate(velocity.sym[1], sample_points)
).reshape(-1)

# %% [markdown]
# ### Obtain the analytical reference
#
# Pressure and normal flux are continuous at the interface. The flux is
# constant through the column, and the pressure slope is constant within each
# layer. Use the same gravity in the analytical and numerical models.

# %%
reference = uw.analytic.TwoLayerDarcy(
    mesh,
    k_lower=params.uw_k_lower,
    k_upper=params.uw_k_upper,
    interface=params.uw_interface,
    pressure_drop=params.uw_pressure_drop,
    gravity=params.uw_gravity,
    bottom=params.uw_bottom,
    top=params.uw_top,
)
exact_pressure = np.asarray(reference.evaluate("solution", sample_points)).reshape(-1)
exact_flux = np.full_like(y_coords, float(reference.flux))

# %% [markdown]
# ### Compare pressure and vertical flux
#
# The regression tests require a pressure error of at most 0.01 on the
# default mesh. They check projected flux separately on an interface-aligned
# quad mesh, away from the boundaries and the permeability jump.

# %%
profile = np.column_stack(
    (y_coords, numerical_pressure, exact_pressure, numerical_flux, exact_flux)
)
max_pressure_error = float(np.max(np.abs(numerical_pressure - exact_pressure)))
if uw.mpi.rank == 0:
    print(f"Maximum pressure error: {max_pressure_error:.6g}")

# %% [markdown]
# ### Plot the comparison
#
# Save the pressure and flux comparison locally. The Python entry point can
# also export the sampled profiles as CSV. Warn after saving the requested
# outputs so coarse-mesh runs can be inspected.

# %%
if uw.mpi.rank == 0 and figure_path is not None:
    plot_profile = run_path(str(case_dir / "postprocessing" / "plot_darcy_1d.py"))["plot_profile"]
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plot_profile(profile, figure_path, interface=params.uw_interface)

# %%
if csv_path is not None and uw.mpi.rank == 0:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        csv_path, profile, delimiter=",", comments="",
        header="y,pressure,exact_pressure,vertical_flux,exact_vertical_flux",
    )

# %%
pressure_tolerance = 1.0e-2
if uw.mpi.rank == 0 and (
    not np.isfinite(max_pressure_error) or max_pressure_error > pressure_tolerance
):
    warnings.warn(
        f"Centerline pressure error {max_pressure_error:.6g} is outside "
        f"the benchmark tolerance of {pressure_tolerance:g}.",
        RuntimeWarning,
    )
