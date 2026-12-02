# Running benchmarks

## Install Underworld3

### Latest stable release

Use the [latest stable release](https://github.com/underworldcode/underworld3/releases/latest) for normal benchmark work. Replace `RELEASE_TAG` with the tag shown on the release page, then clone Underworld3 in a separate directory.

```bash
git clone --branch RELEASE_TAG https://github.com/underworldcode/underworld3.git
cd underworld3
```

### Development branch

Use the [`development` branch](https://github.com/underworldcode/underworld3/tree/development) to check compatibility with upcoming changes.

```bash
git clone --branch development https://github.com/underworldcode/underworld3.git underworld3-development
cd underworld3-development
```

### Set up Pixi

From the Underworld3 checkout, configure and activate the runtime environment.

```bash
./uw setup
pixi shell -e runtime
python -c 'import underworld3 as uw; print(uw.__version__, uw.__file__)'
git rev-parse HEAD
```

Choose **Runtime** and answer **No** to adaptive mesh refinement for the demo. Record the Git revision with your results. In the activated shell, change to the benchmark checkout. [Underworld3 installation guide](https://underworld3.readthedocs.io/en/latest/beginner/installation.html)

The repository Dockerfile uses a pinned Underworld3 image. For JupyterLab in a container, run these commands from the benchmark checkout and open the token URL printed by Jupyter.

```bash
docker build -t uw3-benchmarks .
docker run --rm -p 127.0.0.1:8888:8888 uw3-benchmarks
```

## Fast checks and full runs

Run the existing headless numerical checks with:

```bash
python -m pytest -q benchmarks demo
```

For one case, point pytest at its directory:

```bash
python -m pytest -q benchmarks/darcy_1d
```

For a full case or mesh-refinement study, select the resolutions documented in the case README. Use a separate output directory or file name per run. Record the case variant, mesh size, solver options, benchmark commit, Underworld3 revision, and MPI rank count. Plot the numerical error against mesh size and compare with the expected convergence rate where the reference defines one.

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

If the initial installation failed, enter the tagged Underworld3 checkout in that environment and rebuild with `python -m pip install . --no-build-isolation`. Apply the same flag change in the activated shell used to run the tests, since Underworld3 compiles solver kernels at runtime.
