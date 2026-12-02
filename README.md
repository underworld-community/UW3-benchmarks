# Underworld3 Benchmarks

This repository collects benchmarks for Underworld3. The benchmarks compare model results with analytical solutions, published numerical results, or other solvers. Use the cases to reproduce a published setup, check a model change, or test compatibility with a newer Underworld3 version.

## Getting Started

Choose an installation method from the upstream Underworld3 guide for the version you plan to use.

- [Stable installation options](https://github.com/underworldcode/underworld3/blob/main/docs/beginner/installation.md)
- [Development installation options](https://github.com/underworldcode/underworld3/blob/development/docs/beginner/installation.md)

### Run the Darcy flow demo

The demo models flow through two layers with different permeabilities. It plots the computed pressure profile against the analytical solution and uses pytest to check the comparison. With Underworld3 available in your environment, run these commands from the benchmark repository root.

```bash
python demo/benchmark_scripts/run_darcy.py --inputs demo/model_inputs/darcy.toml
python -m pytest -q demo/tests/serial
```

The first command writes a comparison figure to `demo/output/figures/`. The [demo README](demo/README.md) explains the model inputs and shows how to run the two-rank MPI check.

## Benchmark catalog

Browse the [benchmark catalog](docs/benchmark_catalog.md) to find cases by physics, geometry, and reference. The catalog also records which comparisons have been verified and which are still in progress. Each case README is the starting point for its inputs, run commands, and expected results.

## Test Results

| Underworld3 branch | Serial pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [![Stable results for the full serial suite](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml/badge.svg?branch=main&event=push)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml?query=branch%3Amain) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [![Development results for the full serial suite](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml?query=branch%3Amain) |

The badges show the full serial suite on the benchmark repository's default branch, including the demo. Open a workflow run for per-case results and skip reasons. Stable CI uses a pinned release for reproducibility. Development CI follows the upstream development branch. Each job summary records the exact Underworld3 revision. Run the serial suite from the repository root.

```bash
python -m pytest -q benchmarks demo
```

See [Running benchmarks](docs/advanced/running-benchmarks.md) for MPI, full-resolution runs, and refinement studies.

## Contribute a new benchmark

### Get the benchmark files

For a new checkout, clone the benchmark repository.

```bash
git clone https://github.com/gthyagi/UW3-benchmarks.git
cd UW3-benchmarks
```

To update an existing checkout, run this from the repository root while on its default branch.

```bash
git pull --ff-only
```

### Reproduce a benchmark

With Underworld3 available in your environment, follow the commands in the case README. For example, run the transient diffusion model, regenerate its comparison figure, and test that case from the repository root. [Diffusion case README](benchmarks/diffusion/README.md)

```bash
case_dir=benchmarks/diffusion
python "$case_dir/benchmark_scripts/diffusion_model.py" --resolution 20 --output "$case_dir/output/diffusion-profile.csv"
python "$case_dir/postprocessing/plot_diffusion.py" "$case_dir/output/diffusion-profile.csv" --output "$case_dir/output/diffusion-profile.svg"
python -m pytest -q "$case_dir/tests/serial"
```

To reproduce a recorded run, use the benchmark commit and Underworld3 revision listed in its results. In a clean benchmark checkout, replace `BENCHMARK_COMMIT` with the recorded commit SHA.

```bash
git switch --detach BENCHMARK_COMMIT
git rev-parse HEAD
```

### Prepare and submit your case

1. **Fork and copy the demo.** Use the [contribution guide](CONTRIBUTING.md#fork-the-repository-and-get-the-demo) to create `benchmarks/<benchmark_name>/` with its own editable inputs. Use underscores between words in the case name.
2. **Build and document the case.** Put the model in `benchmark_scripts/`, inputs in `model_inputs/`, and plotting code in `postprocessing/`. In the case README, explain what you are reproducing, cite the reference, and give the run commands, expected result, and tolerance.
3. **Run the tests.** Add a numerical pytest in `tests/serial/`. Put MPI checks in `tests/parallel/` or document parallel coverage there. Keep generated figures, reports, and model outputs local. Track only `output/README.md` in the output folder and keep `.h5` and `.hdf5` files out of Git.
4. **Submit the case.** Add it to the catalog, push your branch, and open a pull request. Fill in the checklist and look for the **Benchmark submission** job summary, which reports missing files and test failures together.

The [contribution guide](CONTRIBUTING.md) has the Git commands for copying the demo and submitting your case. The [developer guides](docs/developer/index.md) cover numerical tests, plots, and review.
