# Bunge-inspired mantle convection in an annulus

This benchmark models the effect of a radial viscosity contrast on thermal convection. It follows the [ASPECT annular adaptation](https://aspect-documentation.readthedocs.io/en/v3.1.0/user/cookbooks/cookbooks/bunge_et_al_mantle_convection/doc/bunge_et_al_mantle_convection.html) of the original three-dimensional calculations by [Bunge, Richards, and Baumgardner (1996)](https://doi.org/10.1038/379436a0). Underworld3 solves incompressible Stokes flow with temperature-dependent buoyancy and advances temperature with semi-Lagrangian Crank–Nicolson transport.

The repository variant uses an inner radius of 3480 km, an outer radius of 6370 km, and a stationary viscosity interface 660 km below the outer surface. The lower and upper walls are held at 3450 K and 1060 K. Radially inward gravity is 10 m/s². The reference density is 4500 kg/m³, the thermal expansion coefficient is 2.5 × 10⁻⁵ K⁻¹, and thermal diffusivity is 10⁻⁶ m²/s. There is no internal heating in this variant. The initial condition is the original linear radial profile plus its four angular perturbations. The default walls are both no-slip. The optional `--boundary top-free-slip` retains the original distributed penalty for normal flow near the upper wall and leaves the lower wall no-slip.

| Variant | Upper-mantle viscosity (Pa s) | Lower-mantle viscosity (Pa s) |
| --- | ---: | ---: |
| 1 | 1.7 × 10²⁴ | 1.7 × 10²⁴ |
| 2 | 5.8 × 10²² | 30 × upper |
| 3 (default) | 5.8 × 10²² | 5.8 × 10²² |
| 4 | 7 × 10²¹ | 30 × upper |

The repository variant differs from ASPECT in interface depth (660 km versus 670 km), internal heating (zero versus 10⁻¹² W/kg), and thermal diffusivity (10⁻⁶ versus about 8.9 × 10⁻⁷ m²/s, inferred from ASPECT's conductivity, density, and heat capacity). The [ASPECT input](https://github.com/geodynamics/aspect/blob/v3.1.0/cookbooks/bunge_et_al_mantle_convection/bunge_et_al.prm) uses a free-slip outer wall. The original script's 31-step default is retained. ASPECT compares temperature fields after 5 Gyr, so the default Underworld3 run is a short transient demonstration. Agreement with the ASPECT final fields has not been established.

```sh
python benchmarks/bunge-annulus-convection/bunge_annulus.py --output bunge-annulus.csv
python benchmarks/bunge-annulus-convection/plot_bunge_annulus.py bunge-annulus.csv
python -m pytest -q benchmarks/bunge-annulus-convection
```

The history records elapsed time, area-weighted RMS speed, area-weighted mean temperature, and the top Nusselt number. The velocity is from the Stokes solve at the start of each step. The temperatures and Nusselt number are measured after transport has advanced the temperature. The Nusselt number divides the mean outward temperature gradient at the outer wall by its steady conducting value. Use `--checkpoint-dir` to save velocity, pressure and temperature fields at five-step intervals and the final step. The layered variants also save the material markers.

The stationary check solves source-free conduction on the same annular geometry and compares temperatures with the logarithmic radial solution. Its 20 K tolerance allows for straight elements approximating the circular boundaries. The coupled check uses a coarse mesh and measures nonzero flow, positive outward transport, and a physically bounded mean temperature after one step. These are verification checks for the repository variant. They do not establish long-duration agreement with a published solution.
