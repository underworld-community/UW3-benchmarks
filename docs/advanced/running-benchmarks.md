# Running benchmarks

## Install Underworld3

Choose an installation method from the upstream guide for the version you plan to use.

### Latest stable release

[Stable installation options](https://github.com/underworldcode/underworld3/blob/main/docs/beginner/installation.md)

### Development branch

[Development installation options](https://github.com/underworldcode/underworld3/blob/development/docs/beginner/installation.md)

With Underworld3 available in your environment, run the benchmark commands from the benchmark checkout.

## Run benchmarks in a container

The repository Dockerfile uses a pinned Underworld3 image. For JupyterLab in a container, run these commands from the benchmark checkout and open the token URL printed by Jupyter.

```bash
docker build -t uw3-benchmarks .
docker run --rm -p 127.0.0.1:8888:8888 uw3-benchmarks
```

## Fast checks and full runs

Run the existing headless numerical checks with:

```bash
python -m pytest -q benchmarks
```

For one case, point pytest at its directory:

```bash
python -m pytest -q benchmarks/darcy_1d
```

For a full case or mesh-refinement study, select the resolutions documented in the case README. Use a separate output directory or file name per run. Record the case variant, mesh size, solver options, benchmark commit, Underworld3 revision, and MPI rank count. Plot the numerical error against mesh size and compare with the expected convergence rate where the reference defines one.

## Run interactively

With Jupytext enabled in Jupyter, open the benchmark's `.py` file as a notebook and select the Underworld3 kernel. Run the cells in order, then edit the inputs and rerun the comparison. Use the working directory specified in the case README and keep generated outputs local. Darcy uses its `benchmark_scripts/` directory so `../output/` resolves inside the case. [Jupytext notebook formats](https://jupytext.org/formats/scripts/)

## MPI

Use the MPI launcher from the activated environment. Follow the case README for a parallel invocation and an appropriate comparison against serial results. Establish that a case gathers or reduces quantities across all ranks before treating a reported value as global. A passing serial test alone establishes serial coverage.

Darcy and SolCx keep ordinary pytest checks in `tests/serial/` and opt-in MPI checks in `tests/parallel/`. Run both cases' MPI checks with `python -m pytest -q tests/parallel/mpi_checks.py`. Pytest launches each case on one and two ranks and compares the results. Do not start pytest itself with `mpiexec`. The same checks are available through the [manual GitHub Actions workflow](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-mpi.yml).

## CI results

Stable checks use a pinned Underworld3 release. Development checks use a resolved commit from upstream `development`. Each case README can show the latest completed default-branch result for these two targets. Check the linked logs for the exact benchmark commit, Underworld3 revision, and test scope. A missing or skipped check gives no numerical validation.

## macOS build and JIT linker errors

If the Pixi toolchain strips the explicit `libSystem` dependency and the loader rejects Underworld3 or a compiled solver kernel, apply this workaround from Bash **after** activating the environment:

```bash
export LDFLAGS="${LDFLAGS//-Wl,-dead_strip_dylibs/} -Wl,-needed-lSystem"
```

Apply the same flag change in the activated shell used to run the tests, since Underworld3 compiles solver kernels at runtime.
