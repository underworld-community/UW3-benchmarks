# Two-layer Darcy flow

CI reports: [Stable](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-stable.yml) · [Development](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-development.yml)

This case checks whether Underworld3 reproduces steady pressure and vertical Darcy flux across a four-order permeability jump. The model is posed on a two-dimensional Cartesian box, but its forcing, permeability, and exact solution depend only on the vertical coordinate. This repository's setup is a verification problem for Darcy's law. Its analytical source is Underworld3's [TwoLayerDarcy solution](https://github.com/underworldcode/underworld3/blob/v3.2.0/src/underworld3/analytic/transport.py), which derives the piecewise pressure from flux continuity. The related [upstream regression case](https://github.com/underworldcode/underworld3/blob/v3.2.0/tests/test_1004_DarcyCartesian.py) uses a slightly different interface and tests multiple mesh types.

The nondimensional domain is ([-1,0]^2). Pressure is 0.5 at the bottom and zero at the top, with no side flux. Permeability is (10^{-4}) below (y=-0.25) and 1 above it. The default has zero gravity. The reference vertical flux is positive upward and equals the pressure drop divided by the sum of layer thickness divided by permeability. The exact pressure is continuous and linear within each layer, with slopes set by that same flux.

From the repository root in the supported Underworld3 environment:

```sh
python benchmarks/darcy-1d/darcy_1d.py --output darcy-profile.csv
python benchmarks/darcy-1d/plot_darcy_1d.py darcy-profile.csv --output darcy-profile.svg
python -m pytest -q benchmarks/darcy-1d
```

The CSV contains sampled vertical coordinates, numerical and exact pressure, and numerical and exact vertical flux. The default run uses an unstructured triangular mesh with target cell size 0.05. The pressure test retains the original absolute tolerance of 0.01. The flux test uses a 20-by-20 quad mesh aligned with the interface and compares interior flux in both layers within 1% of the analytical value. Sampling away from the interface and walls limits contamination from the nodal flux projection. The planned CI status badges will cover these headless checks.

Use `--resolution` to vary mesh size. The `--permeability swarm` option preserves the experimental particle-based variant. Its result depends on how particles represent the interface. The standard checks use the coordinate-based permeability field. Set `--gravity 1` to explore how the hydrostatic term changes the pressure and flux.

## Two-rank verification

```bash
python -m pytest -q tests/parallel/mpi_checks.py -k darcy
```

From the repository root, this checks the coordinate-based variant on the
default triangular mesh and the interface-aligned 20-by-20 quad mesh. The
pressure profile must agree with the one-rank result to absolute error
0.0001 and the analytical profile to 0.01. On the quad mesh, the interior
projected flux must agree with both references to 1% relative error.
