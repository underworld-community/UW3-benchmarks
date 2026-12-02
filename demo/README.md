# Getting Started: build a benchmark

CI reports: [Stable](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-stable.yml) · [Development](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/darcy-development.yml)

This demo verifies **steady Darcy flow through two horizontal layers** in Underworld3. It checks how a four-order jump in permeability changes the pressure gradient while the vertical flux stays constant. Pressure is fixed at the top and bottom, the side walls are impermeable, and the default case has zero gravity. The domain, permeability values, and pressure drop define a repository verification case. They are not a claim to reproduce a particular published experiment.

The comparison uses the analytical two-layer solution shipped with Underworld3. Pressure is piecewise linear and continuous at the interface. The numerical pressure profile and interior vertical flux are the observables. See the [full case and source references](../benchmarks/darcy-1d/README.md), the [analytical derivation in Underworld3](https://github.com/underworldcode/underworld3/blob/v3.2.0/src/underworld3/analytic/transport.py), and the [related upstream regression case](https://github.com/underworldcode/underworld3/blob/v3.2.0/tests/test_1004_DarcyCartesian.py).

## Run, plot, and verify

Set up the pinned Underworld3 environment using the [repository quick start](../README.md). From the repository root, with that environment active:

```sh
python demo/model.py --output darcy-profile.csv
python demo/plot.py darcy-profile.csv --output darcy-profile.svg
python -m pytest -q benchmarks/darcy-1d demo
```

The model writes a CSV with numerical and analytical pressure and flux. The plot reads the CSV. The pressure check allows an absolute error of 0.01. The flux check uses an interface-aligned quad mesh and allows 1% relative error at interior points. The demo test verifies that the command-line entry points produce the numerical comparison and figure. The planned CI status badges will report the Darcy case's numerical checks on the default branch.

## Adapt this in your own repository

1. Copy the [Darcy case directory](../benchmarks/darcy-1d/) as a starter. The demo scripts forward to that case so there is one numerical implementation here.
2. Define the problem and its reference in your README. If you are reproducing a publication, give the reference, case identifier, and differences in setup. Define where, when, and how each quantity is measured.
3. Put the simulation in an importable Python function with a command-line entry point. Emit a small results table and make plotting a separate command. Assert physical quantities in pytest using tolerances justified by the reference and mesh.
4. Adapt the [CI workflows](../.github/workflows/) for your case and repository. Use the pinned stable release for pull-request checks and a scheduled upstream Development check on your default branch. Update the case, branch, and repository names in the badge URLs. See [GitHub's workflow badge guide](https://docs.github.com/en/actions/how-tos/monitor-workflows/add-a-status-badge).

See the [benchmark guidelines](../docs/developer/guides/benchmark-guidelines.md) for the full submission checklist.
