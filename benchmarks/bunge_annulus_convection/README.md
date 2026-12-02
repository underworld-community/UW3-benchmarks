# Bunge-inspired mantle convection in an annulus

This benchmark models the effect of a radial viscosity contrast on thermal convection. It follows the [ASPECT annular adaptation](https://aspect-documentation.readthedocs.io/en/v3.1.0/user/cookbooks/cookbooks/bunge_et_al_mantle_convection/doc/bunge_et_al_mantle_convection.html) of the original three-dimensional calculations by [Bunge, Richards, and Baumgardner (1996)](https://doi.org/10.1038/379436a0). Underworld3 solves incompressible Stokes flow with temperature-dependent buoyancy and advances temperature with semi-Lagrangian Crank–Nicolson transport.

The repository variant uses an inner radius of 3480 km, an outer radius of 6370 km, and a stationary viscosity interface 660 km below the outer surface. The lower and upper walls are held at 3450 K and 1060 K. Radially inward gravity is 10 m/s². The reference density is 4500 kg/m³, the thermal expansion coefficient is 2.5 × 10⁻⁵ K⁻¹, and thermal diffusivity is 10⁻⁶ m²/s. There is no internal heating in this variant. The initial condition is the original linear radial profile plus its four angular perturbations. The default walls are both no-slip. The optional `--boundary top-free-slip` retains the original distributed penalty for normal flow near the upper wall and leaves the lower wall no-slip.

| Variant | Upper-mantle viscosity (Pa s) | Lower-mantle viscosity (Pa s) |
| --- | ---: | ---: |
| 1 | 1.7 × 10²⁴ | 1.7 × 10²⁴ |
| 2 | 5.8 × 10²² | 30 × upper |
| 3 (default) | 5.8 × 10²² | 5.8 × 10²² |
| 4 | 7 × 10²¹ | 30 × upper |

The repository variant differs from ASPECT in interface depth (660 km versus 670 km), internal heating (zero versus 10⁻¹² W/kg), and thermal diffusivity (10⁻⁶ versus about 8.9 × 10⁻⁷ m²/s, inferred from ASPECT's conductivity, reference density, and heat capacity). The [ASPECT input](https://github.com/geodynamics/aspect/blob/v3.1.0/cookbooks/bunge_et_al_mantle_convection/bunge_et_al.prm) defaults to the first viscosity profile and a free-slip outer wall. This repository defaults to the third profile and no slip. Its optional free-slip penalty approximates the outer condition.

The initial formula uses the same coefficients, but this script evaluates the angle on [−π, π]. [ASPECT evaluates the azimuth](https://github.com/geodynamics/aspect/blob/v3.1.0/source/utilities.cc) on [0, 2π], so the terms with noninteger angular frequencies start with different values on the lower half of the annulus. For example, the formulas differ by about 82 K on the negative vertical axis before wall conditions are applied.

The 31-step Underworld3 default reached 55.91 Myr in the v3.2.0 run. The ASPECT cookbook compares temperature fields at 5 Gyr. The local conducting and short coupled checks verify this repository's setup. Agreement with the published final fields remains unverified.

```sh
case_dir=benchmarks/bunge_annulus_convection
python "$case_dir/benchmark_scripts/bunge_annulus.py" --output "$case_dir/output/bunge-annulus.csv"
python "$case_dir/postprocessing/plot_bunge_annulus.py" "$case_dir/output/bunge-annulus.csv" --output "$case_dir/output/bunge-annulus-history.svg"
python -m pytest -q "$case_dir/tests/serial"
```

Open [the model script](benchmark_scripts/bunge_annulus.py) as a Jupytext notebook to edit and run its input and benchmark cells.
The [original launcher](../../Working/Annulus/Ex_Convection_Annulus_benchmark_scaled.py) still accepts its command-line options.

The history records elapsed time, area-weighted RMS speed, area-weighted mean temperature, and the top Nusselt number. The velocity is from the Stokes solve at the start of each step. The temperatures and Nusselt number are measured after transport has advanced the temperature. The Nusselt number divides the mean outward temperature gradient at the outer wall by its steady conducting value. Use `--checkpoint-dir` to save velocity, pressure and temperature fields at five-step intervals and the final step. The layered variants also save the material markers.

The stationary check solves source-free conduction on the same annular geometry and compares temperatures with the logarithmic radial solution. Its 20 K tolerance allows for straight elements approximating the circular boundaries. The coupled check uses a coarse mesh and measures nonzero flow, positive outward transport, and a physically bounded mean temperature after one step. These are verification checks for the repository variant. They do not establish long-duration agreement with a published solution.
