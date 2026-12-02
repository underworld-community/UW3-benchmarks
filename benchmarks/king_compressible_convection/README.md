# King compressible convection

The TALA and EBA scripts from this repository now share a case directory and runner. Both variants describe two-dimensional, isoviscous free-slip convection on a square at Rayleigh number 10000 and dissipation number 0.5. Temperature is 1 at the bottom and 0 at the top with insulated side walls. The initial temperature uses the legacy clipped sinusoidal perturbation. This is a short-run adaptation of [King et al. (2010)](https://doi.org/10.1111/j.1365-246X.2009.04413.x). For steady-state comparisons across the paper's configurations see [ASPECT's King benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/king2dcompressible/README.html).

In EBA the velocity is divergence free, and the energy equation includes shear heating and adiabatic heating/cooling. In TALA the reference density is `exp(0.5(1-y))`, with `y=1` at the top. The continuity constraint is `div(ρ̄u)=0`. The model uses the three-dimensional compressible trace correction to Newtonian stress and contracts that stress with strain rate for viscous heating. The energy equation places inverse density outside the temperature Laplacian. The implementation corrects the conservative diffusion operator to recover this form. These choices follow the equations documented for the case. The old scripts attached the stress correction to an unused solver attribute and applied inverse density inside the heat flux. Depth-only buoyancy is absorbed into the pressure in both variants.

```sh
python benchmarks/king_compressible_convection/benchmark_scripts/king_convection.py --formulation tala --output benchmarks/king_compressible_convection/output/king-tala.csv
python benchmarks/king_compressible_convection/benchmark_scripts/king_convection.py --formulation eba --output benchmarks/king_compressible_convection/output/king-eba.csv
python benchmarks/king_compressible_convection/postprocessing/plot_king_convection.py benchmarks/king_compressible_convection/output/king-tala.csv --output benchmarks/king_compressible_convection/output/king-convection.svg
python -m pytest -q benchmarks/king_compressible_convection/tests/serial
```

The fast tests use the exact unperturbed conductive state. Both boundary Nusselt numbers must remain within 0.005 of one and RMS velocity below 0.001. The SLCN histories and diagnostics run through two steps. The published steady-state metrics and energy balance, nonlinear sensitivity at higher resolution, MPI, and restart are still pending.
