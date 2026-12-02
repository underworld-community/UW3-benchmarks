# Underworld3 Benchmarks

This repository collects benchmarks for Underworld3. The benchmarks compare model results with analytical solutions, published numerical results, or other solvers. Use the cases to reproduce a published setup, check a model change, or test compatibility with a newer Underworld3 version.

## Getting Started

Clone or download this repository, then choose an Underworld3 version for your separate checkout.

- **[Latest stable release](https://github.com/underworldcode/underworld3/releases/latest)** is the recommended starting point for running or developing a benchmark.
- **[`development` branch](https://github.com/underworldcode/underworld3/tree/development)** is for checking how a benchmark works with upcoming changes.

Follow the [Underworld3 setup guide](docs/advanced/running-benchmarks.md#install-underworld3) to get the release or branch you chose. From that checkout, set up the Pixi environment.

```bash
./uw setup
pixi shell -e runtime
```

Choose **Runtime** and answer **No** to adaptive mesh refinement for the demo. In the activated shell, change to your UW3-benchmarks checkout.

### Run the Darcy flow demo

The demo models flow through two layers with different permeabilities. It plots the computed pressure profile against the analytical solution and uses pytest to check the comparison.

```bash
python demo/benchmark_scripts/run_darcy.py --inputs demo/model_inputs/darcy.toml
python -m pytest -q demo/tests/serial
```

The first command writes a comparison figure to `demo/output/figures/`. The [demo README](demo/README.md) explains the model inputs and shows how to run the two-rank MPI check.

## Benchmark catalog

Browse the [benchmark catalog](docs/benchmark_catalog.md) to find cases by physics, geometry, and reference. The catalog also records which comparisons have been verified and which are still in progress. Each case README is the starting point for its inputs, run commands, and expected results.

## Test Results

| Underworld3 branch | Pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [Stable results](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [Development results](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml) |

Stable CI uses a pinned release for reproducibility. Development CI follows the upstream development branch. Each job summary records the exact Underworld3 revision. Run the serial suite from the repository root.

```bash
python -m pytest -q benchmarks demo
```

See [Running benchmarks](docs/advanced/running-benchmarks.md) for MPI, full-resolution runs, and refinement studies.

## Contribute a new benchmark

1. **Fork and copy the demo.** Use the [contribution guide](CONTRIBUTING.md#fork-the-repository-and-get-the-demo) to create `benchmarks/<benchmark_name>/` with its own editable inputs. Use underscores between words in the case name.
2. **Build and document the case.** Put the model in `benchmark_scripts/`, inputs in `model_inputs/`, and plotting code in `postprocessing/`. In the case README, explain what you are reproducing, cite the reference, and give the run commands, expected result, and tolerance.
3. **Run the tests.** Add a numerical pytest in `tests/serial/`. Put MPI checks in `tests/parallel/` or document parallel coverage there. Keep generated figures, reports, and model outputs local. Track only `output/README.md` in the output folder and keep `.h5` and `.hdf5` files out of Git.
4. **Submit the case.** Add it to the catalog, push your branch, and open a pull request. Fill in the checklist and look for the **Benchmark submission** job summary, which reports missing files and test failures together.

The [contribution guide](CONTRIBUTING.md) has the Git commands for copying the demo and submitting your case. The [developer guides](docs/developer/index.md) cover numerical tests, plots, and review.
