# Blankenbach convection, case 1a

This case solves isoviscous thermal convection in a nondimensional unit square at Rayleigh number 10000. All velocity boundaries are free slip. Temperature is 1 at the bottom and 0 at the top, with insulated side walls. Viscosity and thermal diffusivity are 1. The perturbed run starts from the conductive profile plus the legacy sinusoidal perturbation of amplitude 0.1.

The v3.2.0 migration retains triangular elements, quadratic velocity, linear pressure, cubic temperature, and semi-Lagrangian Crank–Nicolson transport. The Stokes solve absorbs the conductive background's hydrostatic force into pressure. Nusselt numbers now come from the temperature gradient integrated on each boundary. The legacy script approximated these integrals with a Gaussian layer. RMS velocity is the square root of the domain integral of squared speed. Velocity in each output row is from the Stokes solve immediately before that temperature update.

The [published case 1a](https://doi.org/10.1111/j.1365-246X.1989.tb05511.x) has steady Nusselt number 4.884409 and RMS velocity 42.864947, as tabulated in the [ASPECT reference statistics](https://github.com/geodynamics/aspect/blob/v3.1.0/benchmarks/blankenbach/reference_statistics.txt). A five-step default run starts a transient. To compare with the published values, vary resolution and continue until both surface fluxes and velocity have settled.

```sh
python benchmarks/blankenbach_convection/benchmark_scripts/blankenbach_model.py --resolution 16 --steps 5 --output benchmarks/blankenbach_convection/output/history.csv
python benchmarks/blankenbach_convection/postprocessing/plot_convection.py benchmarks/blankenbach_convection/output/history.csv --output benchmarks/blankenbach_convection/output/history.svg
python -m pytest -q benchmarks/blankenbach_convection/tests/serial
```

The fast test uses the exact unperturbed conductive state on a coarse mesh. It requires both Nusselt numbers to be within 0.003 of one and RMS velocity below 0.001 after two transport steps. The check covers the coupled solver and boundary diagnostics. Published steady-state agreement, corner fluxes, normal stress, restart, and MPI remain to be verified.
