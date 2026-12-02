# SolCx Stokes benchmark

| Underworld3 branch | Serial pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [![Stable results for the SolCx serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/solcx-stable.yml/badge.svg?branch=main&event=push)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/solcx-stable.yml?query=branch%3Amain) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [![Development results for the SolCx serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/solcx-development.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/solcx-development.yml?query=branch%3Amain) |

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

## Run and test

From the repository root in the supported Underworld3 environment:

```bash
python benchmarks/solcx/benchmark_scripts/solcx_model.py
python -m pytest -q benchmarks/solcx/tests/serial
```

Edit the notebook's **Benchmark inputs** cell to choose the mesh resolutions and solver.
The notebook starts with the original 64-by-64 mesh. The default command-line
run uses 8, 16, 32, and 64 cells per side.
The notebook uses `uw.Params`, so the same settings can be overridden with
PETSc-style flags such as `-uw_resolutions 8,16` and `-uw_iterative true`.
The existing `--resolution 8 16` and `--iterative` options are also available.
Use even resolutions to align the mesh with the viscosity jump. The runner
passes the errors in memory to `postprocessing/` and saves the convergence
plot in `output/figures/`. Set `show_plot = True` in the notebook or pass
`--show-plot` for single-rank views of the forcing, pressure, and velocity.
Use `output/reports/` for local reports and PDFs.
Generated files stay local. Do not commit or upload HDF5 output.

The [original launcher](../../Working/Cartesian/Ex_Stokes_Cartesian_SolCx.py)
accepts its existing command-line options and defaults to 64 cells per side.
To export a local CSV, pass `--output` with a path under `output/`. For a
convergence plot, include at least two mesh resolutions in the CSV and pass
it to [the plot script](postprocessing/solcx_plot.py).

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
python -m pytest -q benchmarks/solcx/tests/parallel/ptest_1015_solcx.py
```

The check launches the CLI with one and two MPI ranks at 8 and 16 cells per
side. Both runs use the iterative Stokes solver, including on one rank via
`--iterative`. At the original solver tolerances, the two-rank pressure error
was about 0.113 at 16 cells even though the velocity already matched. Tighter
outer and field-split tolerances recover the same pressure error on both rank
counts while keeping the original numerical acceptance thresholds. The test
also requires the one- and two-rank error norms to agree within 2% at each
resolution. The default one-rank CLI still uses LU.
