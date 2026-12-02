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
# # ISMIP-HOM Experiment B
#
# Start with the flat Newtonian verification variant. Compare surface velocity
# and basal shear with the flat-slab references before trying the wavy bed.
#
# See the [case README](../README.md) for the reference and validation scope.

# %% [markdown]
# ## Imports and material constants

# %%
"""Run a legacy ISMIP-HOM B port or its flat Newtonian verification case."""

import argparse
import csv
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw

WAVELENGTHS_KM = (5, 10, 20, 40, 80, 160)
SECONDS_PER_YEAR = 365 * 24 * 60 * 60
HEIGHT_M = 2000.0
MEAN_BED_M = 1000.0
BED_AMPLITUDE_M = 500.0
VELOCITY_SCALE_M_PER_YEAR = 100.0
GRAVITY = 9.81
SLOPE_DEG = 0.5
ICE_DENSITY = 910.0
ROCK_DENSITY = 2700.0
ROCK_VISCOSITY = 1.0e19
NEWTONIAN_ICE_VISCOSITY = 1.0e14
GLEN_A = 1.0e-16  # Pa^-3 year^-1
GLEN_N = 3
ICE_VISCOSITY_BOUNDS = (1.0e10, 1.0e15)  # Pa s


# %% [markdown]
# ## Benchmark inputs and scales
#
# The notebook starts with the flat Newtonian verification problem. Switch
# to `experiment-b` and a fitted mesh to try the nonlinear wavy-bed port.

# %% tags=["active-ipynb"]
# variant = 'flat-newtonian'
# wavelength_km = 5
# resolution = (8, 8)
# mesh_mode = 'rectangular'
# sample_count = 5

# %%
def model_scales(wavelength_km: int):
    """Return the dimensional length, velocity, stress, and viscosity scales."""
    wavelength_m = wavelength_km * 1e3
    velocity_scale_si = VELOCITY_SCALE_M_PER_YEAR / SECONDS_PER_YEAR
    force_scale = ICE_DENSITY * GRAVITY
    stress_scale = force_scale * wavelength_m
    viscosity_scale = stress_scale * wavelength_m / velocity_scale_si
    return wavelength_m, velocity_scale_si, stress_scale, viscosity_scale

# %% tags=["active-ipynb"]
# flat = variant == 'flat-newtonian'
# wavelength_m, velocity_scale_si, stress_scale, viscosity_scale = model_scales(wavelength_km)

# %% [markdown]
# ## Bed geometry, mesh, and solution fields
#
# The wavy-bed mesh can be rectangular, clustered near the interface, or
# fitted. The flat verification always uses the rectangular mesh.

# %%
def bed_height(x_normalized, flat: bool) -> np.ndarray:
    """Return bed height in metres for x divided by the wavelength."""
    amplitude = 0.0 if flat else BED_AMPLITUDE_M
    return MEAN_BED_M + amplitude * np.sin(2 * np.pi * x_normalized)


def _deform(mesh, wavelength_m: float, mode: str) -> None:
    """Adapt the vertices without depending on their storage order."""
    if mode == "rectangular":
        return
    coords = np.asarray(mesh.X.coords).copy()
    y_m = coords[:, 1] * wavelength_m
    bed_m = bed_height(coords[:, 0], flat=False)
    margin = np.where(y_m <= bed_m, bed_m, HEIGHT_M - bed_m)
    if mode == "structured":
        offset = y_m - bed_m
        new_y = bed_m + offset * (np.abs(offset) / margin)**0.25
    else:
        # Half the vertical layers lie on each side of the fitted interface.
        fraction = (y_m - MEAN_BED_M) / MEAN_BED_M
        margin = np.where(fraction <= 0, bed_m, HEIGHT_M - bed_m)
        new_y = bed_m + margin * np.sign(fraction) * np.abs(fraction)**1.2
    coords[:, 1] = new_y / wavelength_m
    mesh.deform(coords)


def build_fields(wavelength_m, resolution, mesh_mode, *, flat):
    """Build the selected mesh and the velocity and pressure fields."""
    mesh = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, HEIGHT_M / wavelength_m),
        elementRes=resolution, qdegree=3,
    )
    if not flat:
        _deform(mesh, wavelength_m, mesh_mode)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    return mesh, velocity, pressure

# %% tags=["active-ipynb"]
# mesh, velocity, pressure = build_fields(wavelength_m, resolution, mesh_mode, flat=flat)
# mesh

# %% [markdown]
# ## Rock and ice rheology, forcing, and boundary conditions
#
# The wavy-bed port assigns density and viscosity through a material swarm
# and uses a bounded Glen viscosity. For the flat reference, use two Newtonian
# layers and prescribe the exact developed velocity on the sides.

# %%
def flat_reference(y):
    """Analytical horizontal velocity in m/s and shear stress in Pa."""
    ice_thickness = HEIGHT_M - MEAN_BED_M
    downslope_gravity = GRAVITY * np.sin(np.deg2rad(SLOPE_DEG))
    rock_force = ROCK_DENSITY * downslope_gravity
    ice_force = ICE_DENSITY * downslope_gravity

    def rock_velocity(level):
        return (
            rock_force * (MEAN_BED_M * level - level**2 / 2)
            + ice_force * ice_thickness * level
        ) / ROCK_VISCOSITY

    z = y - MEAN_BED_M
    ice_velocity = rock_velocity(MEAN_BED_M) + ice_force * (
        ice_thickness * z - z**2 / 2
    ) / NEWTONIAN_ICE_VISCOSITY
    basal_stress = ice_force * ice_thickness
    return rock_velocity(y), ice_velocity, basal_stress


def configure_stokes(mesh, velocity, pressure, wavelength_m, velocity_scale_si, viscosity_scale, *, flat):
    """Configure the Stokes equations and keep both swarm objects available."""
    swarm = material = None
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")

    if flat:
        # Prescribe the exact developed inflow/outflow for this verification
        # variant. The interior and its traction-free top are part of the solve.
        y_m = mesh.X[1] * wavelength_m
        rock_ux, ice_ux, _ = flat_reference(y_m)
        exact_ux = sympy.Piecewise(
            (rock_ux, y_m < MEAN_BED_M), (ice_ux, True),
        ) / velocity_scale_si
        stokes.add_dirichlet_bc((exact_ux, 0.0), "Left")
        stokes.add_dirichlet_bc((exact_ux, 0.0), "Right")
        ice_mask = sympy.Piecewise((0, y_m < MEAN_BED_M), (1, True))
        density_ratio = (ROCK_DENSITY + (ICE_DENSITY - ROCK_DENSITY) * ice_mask) / ICE_DENSITY
        viscosity = (
            ROCK_VISCOSITY + (NEWTONIAN_ICE_VISCOSITY - ROCK_VISCOSITY) * ice_mask
        ) / viscosity_scale
    else:
        swarm = uw.swarm.Swarm(mesh=mesh)
        material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2)
        swarm.populate()
        x, y = np.asarray(swarm.coords).T
        material.data[:, 0] = (y * wavelength_m > bed_height(x, flat=False)).astype(int)
        density_ratio = material.createMask([ROCK_DENSITY / ICE_DENSITY, 1.0])
        strain_per_year = stokes.Unknowns.Einv2 * VELOCITY_SCALE_M_PER_YEAR / wavelength_m
        rate_floor = sympy.Max(strain_per_year, 1.0e-15)
        ice_viscosity_si = (
            0.5 * GLEN_A**(-1.0 / GLEN_N) * rate_floor**((1 - GLEN_N) / GLEN_N)
            * SECONDS_PER_YEAR
        )
        ice_viscosity = sympy.Min(
            sympy.Max(ice_viscosity_si, ICE_VISCOSITY_BOUNDS[0]),
            ICE_VISCOSITY_BOUNDS[1],
        ) / viscosity_scale
        viscosity = material.createMask([ROCK_VISCOSITY / viscosity_scale, ice_viscosity])

    # Keep the original port's slope-parallel force and open lateral sides.
    stokes.bodyforce = sympy.Matrix([density_ratio * np.sin(np.deg2rad(SLOPE_DEG)), 0])
    stokes.tolerance = 1.0e-6
    if uw.mpi.size == 1:
        stokes.petsc_options["pc_type"] = "lu"
    return stokes, viscosity, swarm, material

# %% tags=["active-ipynb"]
# stokes, viscosity, swarm, material = configure_stokes(
#     mesh, velocity, pressure, wavelength_m, velocity_scale_si, viscosity_scale,
#     flat=flat,
# )
# stokes.bodyforce

# %% [markdown]
# ## Solve the Stokes system
#
# A constant-viscosity solve initializes the nonlinear case. On the
# structured mesh, ramp from Newtonian viscosity to the full Glen law.

# %%
def solve_stokes(stokes, viscosity, material, viscosity_scale, mesh_mode, *, flat):
    """Run the selected linear or nonlinear Stokes calculation."""
    constitutive = stokes.constitutive_model.Parameters
    if not flat:
        constitutive.shear_viscosity_0 = 1.0
        stokes.solve(zero_init_guess=True)
        if stokes.snes.getConvergedReason() <= 0:
            raise RuntimeError("ISMIP-HOM B initial linear solve did not converge.")
    if not flat and mesh_mode == "structured":
        # A direct nonlinear restart diverges on this mesh. Ramp from a
        # Newtonian ice viscosity before the final solve with full Glen rheology.
        warm_viscosity = material.createMask([
            ROCK_VISCOSITY / viscosity_scale, NEWTONIAN_ICE_VISCOSITY / viscosity_scale,
        ])
        for blend in (0.0, 0.25, 0.5, 0.75):
            constitutive.shear_viscosity_0 = (1.0 - blend) * warm_viscosity + blend * viscosity
            stokes.solve(zero_init_guess=False)
            if stokes.snes.getConvergedReason() <= 0:
                raise RuntimeError(f"ISMIP-HOM B viscosity continuation failed at blend {blend}.")
    constitutive.shear_viscosity_0 = viscosity
    stokes.solve(zero_init_guess=flat)
    reason = stokes.snes.getConvergedReason()
    if reason <= 0:
        raise RuntimeError(f"ISMIP-HOM B Stokes solve did not converge (SNES reason {reason}).")

# %% tags=["active-ipynb"]
# solve_stokes(stokes, viscosity, material, viscosity_scale, mesh_mode, flat=flat)

# %% [markdown]
# ## Surface velocity and basal shear stress
#
# Sample near the surface and just above the bed. The flat case includes
# independent developed-flow reference values.

# %%
def sample_profiles(stokes, velocity, wavelength_m, stress_scale, sample_count, *, flat):
    """Sample dimensional surface speed and Cartesian basal shear."""
    x = np.linspace(0.05, 0.95, sample_count)
    offset_m = 1.0e-3
    top_coords = np.column_stack([x, np.full_like(x, (HEIGHT_M - offset_m) / wavelength_m)])
    basal_coords = np.column_stack([x, (bed_height(x, flat) + offset_m) / wavelength_m])
    surface_ux = uw.function.global_evaluate(velocity.sym[0], top_coords)
    basal_shear = uw.function.global_evaluate(stokes.stress[0, 1], basal_coords)
    result = {
        "x_fraction": x,
        "surface_velocity_m_per_year": np.asarray(surface_ux).ravel() * VELOCITY_SCALE_M_PER_YEAR,
        "basal_shear_pa": np.asarray(basal_shear).ravel() * stress_scale,
    }
    if flat:
        _, reference_velocity, reference_stress = flat_reference(HEIGHT_M)
        result["surface_reference_m_per_year"] = np.full_like(
            x, reference_velocity * SECONDS_PER_YEAR,
        )
        result["basal_reference_pa"] = np.full_like(x, reference_stress)
    return result

# %% tags=["active-ipynb"]
# profiles = sample_profiles(stokes, velocity, wavelength_m, stress_scale, sample_count, flat=flat)
# profiles

# %% [markdown]
# ## Compare the two profiles

# %% tags=["active-ipynb"]
# import matplotlib.pyplot as plt
#
# fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
# for axis, field, reference, label in (
#     (axes[0], "surface_velocity_m_per_year", "surface_reference_m_per_year", "Surface speed (m/year)"),
#     (axes[1], "basal_shear_pa", "basal_reference_pa", "Basal shear stress (Pa)"),
# ):
#     axis.plot(profiles["x_fraction"], profiles[field], label="Underworld3")
#     if reference in profiles:
#         axis.plot(profiles["x_fraction"], profiles[reference], "--", label="Analytical")
#     axis.set_ylabel(label)
# axes[0].legend(frameon=False)
# axes[1].set_xlabel("Distance / wavelength")
# plt.show()

# %% [markdown]
# ## Compose the same stages for the CLI and tests

# %%
def solve(
    variant: str, wavelength_km: int, resolution: tuple[int, int], mesh_mode: str,
    sample_count: int = 101,
) -> dict:
    flat = variant == "flat-newtonian"
    wavelength_m, velocity_scale_si, stress_scale, viscosity_scale = model_scales(wavelength_km)
    mesh, velocity, pressure = build_fields(wavelength_m, resolution, mesh_mode, flat=flat)
    stokes, viscosity, swarm, material = configure_stokes(
        mesh, velocity, pressure, wavelength_m, velocity_scale_si, viscosity_scale,
        flat=flat,
    )
    solve_stokes(stokes, viscosity, material, viscosity_scale, mesh_mode, flat=flat)
    return sample_profiles(stokes, velocity, wavelength_m, stress_scale, sample_count, flat=flat)

# %% [markdown]
# ## Command-line entry point

# %%
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("experiment-b", "flat-newtonian"), default="experiment-b")
    parser.add_argument("--wavelength-km", type=int, choices=WAVELENGTHS_KM, default=5)
    parser.add_argument("--resolution", type=int, nargs=2, default=(160, 64), metavar=("NX", "NY"))
    parser.add_argument("--mesh-mode", choices=("rectangular", "structured", "fitted"), default="fitted")
    parser.add_argument("--output", type=Path, help="Optional CSV path for velocity and stress profiles")
    args = parser.parse_args()
    if any(value < 4 for value in args.resolution) or args.resolution[1] % 2:
        parser.error("Use at least four cells per direction and an even NY.")

    result = solve(args.variant, args.wavelength_km, tuple(args.resolution), args.mesh_mode)
    if uw.mpi.rank == 0:
        for name, values in result.items():
            if name != "x_fraction":
                print(f"{name}: [{np.min(values):.6g}, {np.max(values):.6g}]")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(result)
                writer.writerows(zip(*result.values()))

# %% tags=["active-py"]
if __name__ == "__main__":
    main()
