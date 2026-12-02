# Viscoplastic brick compression

This case measures shear-band angles around a weak viscous inclusion in a
compressing frictional medium. The problem follows [Kaus (2010)](https://doi.org/10.1016/j.tecto.2009.08.042)
and the instantaneous brick experiment in [Glerum et al. (2018), §3.2](https://doi.org/10.5194/se-9-267-2018).

The model solves incompressible Stokes flow in a 40 km by 10 km box. Gravity
is 9.81 m/s² and density is 2700 kg/m³. The bottom is impermeable and
allows tangential motion. The top is traction-free. The sidewalls have
horizontal velocities of 2 × 10⁻¹¹ m/s directed inward and zero vertical
velocity. The bottom-centered brick is 1.25 km wide and 625 m high, with a
viscosity of 10²⁰ Pa s. The surrounding medium starts at 10²⁵ Pa s, and
its viscoplastic viscosity combines the initial viscosity and the yield
viscosity by their harmonic sum plus 10¹⁹ Pa s. Yield stress is
\(C\cos\alpha + P_\mathrm{lith}\sin\alpha\), with cohesion \(C\) of
40 MPa. The code retains the original script's angle mapping
`alpha = arctan(radians(input_friction))`.

The Glerum et al. implementation uses a smaller inclusion, leaves vertical
sidewall velocity free, uses the input friction angle directly, and locates
shear bands at prescribed horizontal positions. This case preserves the
repository's original setup. It uses horizontal strain-rate profiles at
1 and 1.5 km above the bottom, selecting the strongest peak on each side of
the midpoint. The reported angle is measured above horizontal. A missing
peak gives a missing angle, and profiles with multiple peaks require review
to confirm that both samples track the same band.

Run from the repository root with Underworld3 v3.2.0:

```sh
python benchmarks/viscoplastic_brick/benchmark_scripts/brick_model.py
python benchmarks/viscoplastic_brick/postprocessing/plot_brick.py --profile \
  benchmarks/viscoplastic_brick/output/profile-linear.csv --output benchmarks/viscoplastic_brick/output/profile.svg
python -m pytest -q benchmarks/viscoplastic_brick
```

The default mesh has 128 by 32 elements. Use `--resolution 64` or higher
for a refinement study. Use a separate `--output` directory for each
resolution. Each run writes a metrics CSV and dimensional strain-rate
profiles.

The fast test checks numerical mass balance for the linear initialization on the smaller
64 by 16 mesh. The prescribed side inflows sum to 2 nondimensional units, so
the continuum top outflow is 2 with an impermeable bottom. The check permits
0.1% discretization error. The v3.2.0 serial runs measured 2.0014691 on this
coarse mesh and 1.9997104 on the 128 by 32 mesh. Integrating the sampled top
velocity independently confirmed the coarse-mesh value.

The nonlinear sweep remains experimental. The original tolerance and 500-step
iteration limit do not converge at zero friction on the 64 by 16 mesh in
v3.2.0. Use `--friction 0 5 10 15 20 25 30` to attempt the legacy sweep. The
run stops on nonconvergence. For a completed sweep, plot its `metrics.csv` with
`python benchmarks/viscoplastic_brick/postprocessing/plot_brick.py <metrics.csv>`. The plot
shows the legacy case alongside the Roscoe, Arthur, and Coulomb theoretical
angles from Glerum et al. The differences in setup and sampling make the
theory lines qualitative context. Published shear-angle validation and MPI
checks are pending.
