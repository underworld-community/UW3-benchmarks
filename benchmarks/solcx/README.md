# SolCx Stokes benchmark

CI reports: [Stable](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/solcx-stable.yml) · [Development](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/solcx-development.yml)

SolCx measures how accurately the Stokes solver handles a sharp lateral
viscosity jump. The two-dimensional nondimensional domain is the unit square.
Viscosity is 1 for x < 0.5 and 10⁶ for x ≥ 0.5. The vertical body force is
cos(πx) sin(πy). All four walls are free slip. The mesh is aligned with the
interface and uses Q2 velocity, continuous Q1 pressure, and quadrature degree 3.
The spatial pressure discretization smooths the exact jump over nearby cells,
so the pressure error decreases more slowly than the velocity error.

We reproduce the 10⁶ contrast example in [Duretz et al. (2011), §4.1.1](https://doi.org/10.1029/2011GC003567)
using an Underworld3 finite-element discretization. See also
[Thieulot and Bangerth (2025)](https://doi.org/10.5194/se-16-457-2025) for a
comparison across finite elements. The reference is the
[tagged Underworld3 SolCx analytical solution](https://github.com/underworldcode/underworld3/blob/v3.2.0/src/underworld3/analytic/velic.py),
a transcription of the Velic kernel, with the forcing sign defined by
Underworld3's momentum convention. The error norms here are relative L₂ norms
over the entire domain, so they are not the same as the L₁ curves reported
by Duretz et al. The pressure comparison removes the domain mean of each
field because pressure is defined up to a constant.

From the repository root, in the Underworld3 runtime environment:

```bash
python benchmarks/solcx/solcx_model.py --resolution 8 16 32 64 --output output/solcx/errors.csv
python benchmarks/solcx/solcx_plot.py output/solcx/errors.csv output/solcx/refinement.png
python -m pytest -q benchmarks/solcx
```

The default resolution is 64 cells per side. Use an even resolution to keep
the viscosity interface on a cell boundary. The model writes one row per
resolution to the CSV. It leaves generated mesh files in the working
directory. The previous script path in `Working/Cartesian/` runs the same
benchmark. Plotting is optional and uses only the CSV and Matplotlib.

## Validation

Measured in the Underworld3 v3.2.0 runtime, in serial:

| Cells per side | Velocity relative L₂ | Pressure relative L₂ |
|---:|---:|---:|
| 8 | 0.010619 | 0.139462 |
| 16 | 0.001323 | 0.082332 |
| 32 | 0.000165 | 0.056431 |
| 64 | 0.0000207 | 0.039175 |

The short regression test requires both errors to decrease from 8 to 16
cells per side and requires the 16-cell errors to stay below 0.002 for
velocity and 0.10 for pressure. These ceilings leave margin over the measured
errors for solver and platform variation. Larger runs document convergence.

## Two-rank verification

Run the MPI check from the repository root in the active Underworld3 environment:

```bash
python -m pytest -q tests/parallel/mpi_checks.py -k solcx
```

The check launches the CLI with one and two MPI ranks at 8 and 16 cells per
side. Both runs use the iterative Stokes solver, including on one rank via
`--iterative`. At the original solver tolerances, the two-rank pressure error
was about 0.113 at 16 cells even though the velocity already matched. Tighter
outer and field-split tolerances recover the same pressure error on both rank
counts while keeping the original numerical acceptance thresholds. The test
also requires the one- and two-rank error norms to agree within 2% at each
resolution. The default one-rank CLI still uses LU.
