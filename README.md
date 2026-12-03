# Underworld3 Benchmarks

This repository collects benchmarks for Underworld3. The benchmarks compare model results with analytical solutions, published numerical results, or other solvers. Use the cases to reproduce a published setup, check a model change, or test compatibility with a newer Underworld3 version.

## Getting Started

Choose an installation method from the upstream Underworld3 guide for the version you plan to use.

- [Stable installation options](https://github.com/underworldcode/underworld3/blob/main/docs/beginner/installation.md)
- [Development installation options](https://github.com/underworldcode/underworld3/blob/development/docs/beginner/installation.md)

### Run the Darcy flow demo

The demo models flow through two layers with different permeabilities. It plots the computed pressure profile against the analytical solution and uses pytest to check the comparison. With Underworld3 available in your environment, run these commands from the benchmark repository root.

```bash
python benchmarks/demo/benchmark_scripts/run_darcy.py
python -m pytest -q benchmarks/demo/tests/serial
```

The first command writes a comparison figure to `benchmarks/demo/output/figures/`. The [demo README](benchmarks/demo/README.md) explains the model inputs and shows how to run the two-rank MPI check.

## Benchmark catalog

Browse the [benchmark catalog](docs/benchmark_catalog.md) to find cases by physics, geometry, and reference. The catalog also records which comparisons have been verified and which are still in progress. Each case README is the starting point for its inputs, run commands, and expected results.

## Test Results

| Underworld3 branch | Serial pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [![Stable results for the full serial suite](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml/badge.svg?branch=main&event=push)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml?query=branch%3Amain) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [![Development results for the full serial suite](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml/badge.svg?branch=main)](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml?query=branch%3Amain) |

The badges show the full serial suite on the benchmark repository's default branch, including the demo. Open a workflow run for per-case results and skip reasons. Stable CI uses a pinned release for reproducibility. Development CI follows the upstream development branch. Each job summary records the exact Underworld3 revision. Run the serial suite from the repository root.

```bash
python -m pytest -q benchmarks
```

See [Running benchmarks](docs/advanced/running-benchmarks.md) for MPI, full-resolution runs, and refinement studies.

## Contribute a new benchmark

### Create a benchmark directory

Fork this repository on GitHub. Replace `YOUR_GITHUB_USERNAME` with your username and `my_benchmark` with your case name, using underscores between words. If you already have a fork, sync it on GitHub. If you already cloned it, open that checkout and skip the first block.

```bash
git clone --filter=blob:none --sparse https://github.com/YOUR_GITHUB_USERNAME/UW3-benchmarks.git
cd UW3-benchmarks
```

Update your local `main` and check out only the starter files. Create a branch and copy the self-contained demo into a new directory.

```bash
git switch main
git pull --ff-only
git sparse-checkout set .github docs benchmarks/demo
git switch -c add_my_benchmark
case_dir=benchmarks/my_benchmark
git sparse-checkout add "$case_dir"
mkdir "$case_dir" &&
  git archive HEAD benchmarks/demo/ | tar -xf - --strip-components=2 -C "$case_dir"
```

### Prepare and test your case

With Underworld3 active, run the copied starter and its serial tests from the repository root. Adjust the example commands if you rename the files or change the runner options.

```bash
python benchmarks/my_benchmark/benchmark_scripts/run_darcy.py \
  --output benchmarks/my_benchmark/output/figures/comparison.svg
python -m pytest -q benchmarks/my_benchmark/tests/serial
```

Adapt the model, plotter, and tests for your case and rerun the checks. Preserve the Jupytext cells and keep run parameters in an editable cell. Put any required datasets in `model_inputs/`. Document the reference, run commands, expected result, and tolerance in the case README. Add your case to the [benchmark catalog](docs/benchmark_catalog.md).

If you provide MPI tests, run them explicitly. Otherwise, document parallel coverage in `tests/parallel/README.md`.

```bash
python -m pytest -q benchmarks/my_benchmark/tests/parallel/ptest_*.py
```

Keep generated figures, reports, and model outputs local. Track only `output/README.md` in the output folder and keep `.h5` and `.hdf5` files out of Git.

### Commit, push, and open a pull request

```bash
git add benchmarks/my_benchmark/ docs/benchmark_catalog.md
git diff --cached --name-status
git commit -m "Add my_benchmark benchmark"
git push -u origin add_my_benchmark
```

On GitHub, open a pull request from your fork's new branch and complete the checklist. Check the layout locally using the [structure-only check](CONTRIBUTING.md#check-the-layout-without-running-the-model). The **Benchmark submission** job summary reports missing files and test failures.

If you use the GitHub CLI, sign in with `gh auth login` if needed. Open the PR with the following command and fill in the checklist when prompted.

```bash
gh pr create --repo underworld-community/UW3-benchmarks --head YOUR_GITHUB_USERNAME:add_my_benchmark \
  --title "Add my_benchmark benchmark" --template .github/pull_request_template.md
```

See the [contribution guide](CONTRIBUTING.md) for ZIP downloads and PR details, and the [developer guides](docs/developer/index.md) for numerical tests, plots, and review.
