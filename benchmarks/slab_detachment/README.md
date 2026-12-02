# Slab detachment

This model follows the idealized geometry in [Schmalholz (2011)](https://doi.org/10.1016/j.epsl.2011.01.011).
It measures thinning of a dense, vertical slab as it sinks. The
[Glerum et al. (2018) comparison](https://doi.org/10.5194/se-9-267-2018)
and the [ASPECT case](https://aspect-documentation.readthedocs.io/en/stable/user/benchmarks/benchmarks/slab_detachment/doc/slab_detachment.html)
compare the full nonlinear neck-width history. This case verifies the
initial width and the first step using the repository's linear-viscosity variant.

The Cartesian domain is 1000 km wide and 660 km tall. An 80 km thick
lithospheric lid has an 80 km wide slab extending 250 km below it, centered
at 500 km. The mantle and lithosphere have densities of 3150 and 3300 kg/m³.
Gravity is 9.81 m/s². The vertical walls are no-slip and the top and bottom
are impermeable and free-slip. The model solves incompressible Stokes flow
and advances material particles and two lines of edge tracers using half
the solver's estimated timestep.

The mantle viscosity is 10²¹ Pa s. The slab viscosity is 10²⁴ Pa s during
initialization and 2 × 10²³ Pa s during the linear run. `--nonlinear` selects
the inherited power-law exponent of 4 and viscosity cutoffs of 10²¹ and
10²⁵ Pa s. The default cell size is 20 km, giving 50 by 33 elements.

Run from the repository root with Underworld3 v3.2.0:

```sh
python benchmarks/slab_detachment/benchmark_scripts/slab_model.py
python benchmarks/slab_detachment/postprocessing/plot_slab.py benchmarks/slab_detachment/output/metrics.csv \
  --output benchmarks/slab_detachment/output/neck-width.svg
python -m pytest -q benchmarks/slab_detachment
```

The output records time in Myr and the minimum gap estimated from the
innermost edge tracer on each side, in km. The fast test checks the exact
80 km initial tracer width, retention of all 40 tracers, and mirror
symmetry of the neck about 500 km to within 50 m, one part in 400 of the
default cell size. It also checks that the slab both sinks and narrows in
the first step. Use `--steps` and `--cell-size-km` to explore time evolution
or mesh refinement. Give each run a distinct `--output` path to keep its data.
At 20 km resolution, the serial linear run narrowed from 80.0 to 77.62 km
over the first 2.656 Myr. The nonlinear variant narrowed to 74.85 km after
3.124 Myr. A 10-step nonlinear run reached 38.78 km at 15.490 Myr. All 40
tracers remained in the domain in these serial runs.

A publication comparison requires a nonlinear refinement study and a
matched tracer diagnostic. Glerum et al. compare neck width normalized
by 80 km against time normalized by 7.1158 × 10¹⁴ s. The linear first step
does not establish agreement with that curve. MPI and restart validation
are pending. Each run starts from the original geometry. A future restart
mode should be explicit and verify that pressure, velocity, particle
coordinates, material IDs, and time are restored together.
