# Spiegelman notch localization

This case models deformation above a rounded weak seed in a two-layer medium
under compression. The original [Spiegelman et al. (2016)](https://doi.org/10.1002/2015GC006228)
study and [Fraters et al. (2019), §3.2](https://doi.org/10.1093/gji/ggz183)
compare localization and nonlinear convergence across rheologies, mesh sizes,
and driving velocities. The migrated case verifies the linear initialization
for the inherited rounded geometry.

The box is 40 km wide and 10 km deep. The weak lower layer extends roughly
2.5 km above the impermeable, free-slip bottom and rises into the notch at
the center. The top is traction-free. The sidewalls move horizontally
inward at 2.5 mm/year with zero vertical velocity. Density is 2700 kg/m³ and
gravity is 9.81 m/s². The conforming Gmsh regions assign 10²¹ Pa s to the
lower layer and 10²⁴ Pa s to the upper layer in the linear initialization.
This matches the published layer ordering and corrects the legacy script's
reversed assignment of viscosity values to its `Weak` and `Strong` tags.

Run from the repository root with Underworld3 v3.2.0:

```sh
python benchmarks/spiegelman_notch/benchmark_scripts/notch_model.py
python benchmarks/spiegelman_notch/postprocessing/plot_notch.py benchmarks/spiegelman_notch/output/profile-linear.csv \
  --output benchmarks/spiegelman_notch/output/profile-linear.svg
python -m pytest -q benchmarks/spiegelman_notch
```

Use `--level 1` for the fast mesh, `--level 2` for the default mesh, and
`--level 3` or `--level 4` for refinement. Output includes the Gmsh mesh,
a metrics CSV, and the pressure and strain-rate invariant sampled below the
center of the free surface. The reference line in the pressure plot is
\(\rho g z\), where \(z\) is depth. The computed pressure can depart from it
under compression.

The fast serial check tests the layer viscosities at horizontal position
10 km from the center and depths 9 and 3 km, away from the interface. It also
tests that incompressibility balances the prescribed side inflow with an
equal top outflow. The expected nondimensional outflow is 2, with a tolerance
of 10⁻⁶ for the discrete integral. The measured outflow on mesh level 1 was
2.0000000015.

The nonlinear stages remain exploratory. `--stage von-mises` limits the upper
viscosity by strain rate and 100 MPa cohesion. `--stage depth-dependent` adds
the lithostatic term with a 30° friction angle. `--stage drucker-prager` also
keeps the legacy term that adds the solved pressure. Before comparing that
stage against the publication, reconcile the legacy pressure term with the
published yield law, which specifies the dynamic increment separately from
lithostatic pressure. The case stops if a solve fails. Published nonlinear
localization and MPI checks remain pending.
