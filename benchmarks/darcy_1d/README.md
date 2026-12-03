# Two-layer Darcy flow

| Underworld3 branch | Serial pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [![Stable results for the Darcy 1D serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-stable.yml/badge.svg?branch=main&event=push)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-stable.yml?query=branch%3Amain) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [![Development results for the Darcy 1D serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-development.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-development.yml?query=branch%3Amain) |

This case checks whether Underworld3 reproduces steady pressure and vertical Darcy flux across a four-order permeability jump. The model is posed on a two-dimensional Cartesian box, but its forcing, permeability, and exact solution depend only on the vertical coordinate. This repository's setup is a verification problem for Darcy's law. Its analytical source is Underworld3's [TwoLayerDarcy solution](https://github.com/underworldcode/underworld3/blob/v3.2.0/src/underworld3/analytic/transport.py), which derives the piecewise pressure from flux continuity. The related [upstream regression case](https://github.com/underworldcode/underworld3/blob/v3.2.0/tests/test_1004_DarcyCartesian.py) uses a slightly different interface and tests multiple mesh types.

The nondimensional domain is ([-1,0]^2). Pressure is 0.5 at the bottom and zero at the top, with no side flux. Permeability is (10^{-4}) below (y=-0.25) and 1 above it. The default has zero gravity. The reference vertical flux is positive upward and equals the pressure drop divided by the sum of layer thickness divided by permeability. The exact pressure is continuous and linear within each layer, with slopes set by that same flux.

## Run and test

From the repository root in the supported Underworld3 environment:

```sh
python benchmarks/darcy_1d/benchmark_scripts/darcy_1d.py
python -m pytest -q benchmarks/darcy_1d/tests/serial
```

Set the notebook's working directory to `benchmark_scripts/`. It saves
figures in `../output/figures/`. Edit **Choose the benchmark inputs** to change the mesh
type, resolution, and gravity through `uw.Params`. From the command line,
use PETSc-style options such as `-uw_mesh quad -uw_resolution 20 -uw_gravity 1`
or the existing `--mesh`, `--resolution`, and `--gravity` flags.
This case requires no input datasets.
The runner passes the profile in memory to `postprocessing/` and saves the
comparison SVG in `output/figures/`. Set `uw_show_plot=True` in the notebook or
pass `--show-plot` for the optional single-rank PyVista views. Use
`output/reports/` for local reports and PDFs. Generated files stay local.
Do not commit or upload HDF5 output.

The default triangular mesh has target cell size 0.05. The serial pressure test
uses an absolute tolerance of 0.01. Runs above that tolerance save their
requested figures and CSV before reporting a warning. The flux test uses an
interface-aligned 20-by-20 quad mesh and checks the interior flux in each
layer to 1% relative error, with and without gravity. The pressure test
covers both the coordinate-based and particle-based variants. To run the
latter, pass `--permeability swarm`.

The [original launcher](../../Working/Cartesian/Ex_Darcy_1D_benchmark.py)
also accepts the original PETSc options `-uw_res`, `-uw_k1`, `-uw_k2`,
`-uw_max_pressure`, and `-uw_interface_y`. To export a local CSV from the
maintained runner, pass `--output` with a path under `output/`. Pass the CSV
to [the plot script](postprocessing/plot_darcy_1d.py) to regenerate the figure.
For a run with a custom layer boundary, pass its value to the plotter with
`--interface`.

## Two-rank verification

```bash
python -m pytest -q benchmarks/darcy_1d/tests/parallel/ptest_1004_darcy_1d.py
```

From the repository root, this checks the coordinate-based variant on the
default triangular mesh and the interface-aligned 20-by-20 quad mesh. The
pressure profile must agree with the one-rank result to absolute error
0.0001 and the analytical profile to 0.01. On the quad mesh, the interior
projected flux must agree with both references to 1% relative error.
