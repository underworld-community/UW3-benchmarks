# Darcy flow benchmark demo

Use this self-contained demo to run, test, and plot an Underworld3 benchmark. The nondimensional unit square contains two layers separated at $y=-0.25$, with permeability $10^{-4}$ below and $1$ above. Pressure is 0.5 at the bottom and zero at the top, with no side flux. The figure compares pressure and vertical flux with the analytical solution. The serial test checks pressure to an absolute tolerance of 0.01. [Underworld3 analytical solution](https://github.com/underworldcode/underworld3/blob/v3.2.0/src/underworld3/analytic/transport.py)

| Underworld3 branch | Serial pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [![Stable results for the Darcy demo serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-stable.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-stable.yml?query=branch%3Amain) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [![Development results for the Darcy demo serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-development.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-development.yml?query=branch%3Amain) |

## Run and test

Choose an installation method for your Underworld3 version.

- [Stable installation options](https://github.com/underworldcode/underworld3/blob/main/docs/beginner/installation.md)
- [Development installation options](https://github.com/underworldcode/underworld3/blob/development/docs/beginner/installation.md)

Activate your Underworld3 environment and run the following commands from the directory containing this README.

```bash
python benchmark_scripts/run_darcy.py
python -m pytest -q tests/serial
```

The runner passes the computed profile directly to the plotter and saves the comparison in `output/figures/darcy_profile.svg`. Open `benchmark_scripts/run_darcy.py` as a Jupytext notebook to run the cells interactively.

Edit **Choose the benchmark inputs** to change the mesh resolution, mesh type, or gravity. The command-line equivalents are `--resolution`, `--mesh`, and `--gravity`.

| Folder | Contents |
| --- | --- |
| `benchmark_scripts/` | Benchmark runner |
| `model_inputs/` | Input datasets for your benchmark. The demo needs none. |
| `postprocessing/` | Plotting code |
| `tests/serial/` | Analytical pressure comparison and figure check |
| `tests/parallel/` | Opt-in two-rank figure check |
| `output/` | Local figures and reports, including PDFs |

To check figure generation on two ranks, run `python -m pytest -q tests/parallel/ptest_1004_darcy_demo.py` in the same environment. The test launches `mpiexec` and writes to a temporary directory.

**Keep raw model output local.** Do not commit `.h5` or `.hdf5` files or upload them as GitHub Actions artifacts.

To create your own benchmark, copy this folder and adapt its model, inputs, plotter, and tests. Open a copied notebook from its own case directory or its `benchmark_scripts/` directory. [Contribution guide](https://github.com/gthyagi/UW3-benchmarks/blob/main/CONTRIBUTING.md)
