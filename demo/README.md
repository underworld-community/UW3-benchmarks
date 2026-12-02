# Darcy flow benchmark demo

Use this demo to learn how to run, test, and plot an Underworld3 benchmark. It checks pressure and vertical flux in two layers with different permeabilities against an analytical solution. See the [Darcy benchmark](../benchmarks/darcy_1d/README.md) for the model setup, reference, and test tolerances.

| Underworld3 branch | Serial pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [![Stable results for the Darcy demo serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-stable.yml/badge.svg?branch=main&event=push)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-stable.yml?query=branch%3Amain) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [![Development results for the Darcy demo serial pytest](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-development.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/demo-development.yml?query=branch%3Amain) |

Stable results use the pinned [v3.2.0 release](https://github.com/underworldcode/underworld3/releases/tag/v3.2.0).

## Run and test

Choose an installation method for your Underworld3 version.

- [Stable installation options](https://github.com/underworldcode/underworld3/blob/main/docs/beginner/installation.md)
- [Development installation options](https://github.com/underworldcode/underworld3/blob/development/docs/beginner/installation.md)

Activate your Underworld3 environment and run the following commands from the repository root.

```bash
python demo/benchmark_scripts/run_darcy.py --inputs demo/model_inputs/darcy.toml
python -m pytest -q demo/tests/serial
```

The runner passes the computed profile directly to the plotting code and saves a comparison figure in `demo/output/figures/`.

| Folder | Contents |
| --- | --- |
| `benchmark_scripts/` | Benchmark runner |
| `model_inputs/` | Settings shared with the Darcy benchmark |
| `postprocessing/` | Plotting code |
| `tests/serial/` | Analytical pressure comparison and figure check |
| `tests/parallel/` | Opt-in two-rank figure check |
| `output/` | Local figures and reports, including PDFs |

To check figure generation on two ranks, run `python -m pytest -q demo/tests/parallel/ptest_1004_darcy_demo.py` in the same environment. The test launches `mpiexec` itself and writes to a temporary directory.

**Keep raw model output local.** Do not commit `.h5` or `.hdf5` files or upload them as GitHub Actions artifacts.

To create your own benchmark, [copy the demo and its inputs](../CONTRIBUTING.md#fork-the-repository-and-get-the-demo), then follow the [benchmark guidelines](../docs/developer/guides/benchmark-guidelines.md).
