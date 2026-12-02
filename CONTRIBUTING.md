# Contribute a new benchmark

## Fork the repository and get the demo

Select **Fork** on GitHub, or sync your existing fork. Replace `YOUR_GITHUB_USERNAME` with your username and `my_benchmark` with a descriptive case name using underscores. This sparse checkout gets the demo, its Darcy 1D dependency, and the contribution files. If you already cloned your fork, start at `git switch main` from the repository root.

```bash
git clone --filter=blob:none --sparse https://github.com/YOUR_GITHUB_USERNAME/UW3-benchmarks.git
cd UW3-benchmarks
git switch main
git pull --ff-only
git sparse-checkout set .github demo docs \
  benchmarks/darcy_1d/benchmark_scripts benchmarks/darcy_1d/model_inputs benchmarks/darcy_1d/postprocessing
git switch -c add_my_benchmark
git sparse-checkout add benchmarks/my_benchmark
mkdir benchmarks/my_benchmark
git archive HEAD demo/ ':!demo/model_inputs/darcy.toml' | tar -xf - --strip-components=1 -C benchmarks/my_benchmark
mkdir -p benchmarks/my_benchmark/model_inputs
cp benchmarks/darcy_1d/model_inputs/darcy.toml benchmarks/my_benchmark/model_inputs/darcy.toml
```

The demo links to the Darcy benchmark inputs. The commands above give your case its own editable copy. To bring another case into the same checkout, run `git sparse-checkout add benchmarks/<case_name>` with its actual directory name.

The **Code → Download ZIP** option includes the entire repository. If you use it, extract and copy `demo/`, then replace the copied input link with `benchmarks/darcy_1d/model_inputs/darcy.toml` before editing. When ready to submit, create a branch as above and copy the finished case to `benchmarks/my_benchmark/`. [GitHub’s download guide](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives)

## Build and test the case

Choose an installation method for your Underworld3 version.

- [Stable installation options](https://github.com/underworldcode/underworld3/blob/main/docs/beginner/installation.md)
- [Development installation options](https://github.com/underworldcode/underworld3/blob/development/docs/beginner/installation.md)

1. Activate your Underworld3 environment and replace the demo model, inputs, plots, and tests with your case. The demo runner and plotting script both reference `benchmarks/darcy_1d/`. Update those references and the case README.
2. Follow the [benchmark guidelines](docs/developer/guides/benchmark-guidelines.md) for the folder layout, reference publication, numerical tolerances, and tests. Run the model and generate the comparison figure using your documented commands.
3. From the repository root, run `python -m pytest -q benchmarks/my_benchmark/tests/serial`. If you provide an MPI test, pass its `ptest_*.py` file explicitly to pytest. Otherwise, explain parallel coverage in `tests/parallel/README.md`.
4. Keep generated figures, reports, and data local. Track only `output/README.md` inside `output/`. Keep `.h5` and `.hdf5` files out of Git and GitHub Actions artifacts.

## Open a pull request

Add your case to the [benchmark catalog](docs/benchmark_catalog.md). Stage the case and catalog, then review the staged files. Git includes `output/README.md` and ignores generated files in that directory.

```bash
git add benchmarks/my_benchmark/ docs/benchmark_catalog.md
git diff --cached --name-status
git commit -m "Add my_benchmark benchmark"
git push -u origin add_my_benchmark
```

Open a pull request on GitHub. Set the base to the default branch of the repository you want to contribute to. Select your fork and contribution branch as the compare branch. [GitHub’s guide to pull requests from forks](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request-from-a-fork)

Complete the PR checklist with the reference, Underworld3 version, and test commands and results. The **Benchmark submission** job summary reports missing files and test failures together. Each new case needs a passing serial test. Any supplied MPI tests also run. First-time contributors may need a maintainer to approve the workflow run.
