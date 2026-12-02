# Underworld3 Benchmarks

Community benchmarks for checking Underworld3 models against analytical solutions, published results, and other geodynamics codes. Each migrated case documents its comparison, run commands, and numerical checks.

## Getting Started

Use Underworld3 **v3.2.0** for migrated cases. For a first run, start with the [Darcy flow demo](demo/README.md). It shows how to run a model, compare the computed pressure with an analytical solution, regenerate the figure, and run pytest.

The upstream [installation guide](https://underworld3.readthedocs.io/en/latest/beginner/installation.html) covers Pixi, containers, and HPC. To install the release with Pixi, clone the tagged Underworld3 source in a separate checkout:

```bash
git clone --branch v3.2.0 https://github.com/underworldcode/underworld3.git
cd underworld3
./uw setup
pixi shell -e runtime
python -c 'import underworld3 as uw; print(uw.__version__, uw.__file__)'
```

Choose the **Runtime** environment and answer **No** to adaptive mesh refinement for the demo. In the activated shell, change to your benchmark checkout and follow the demo commands. The release source commit is `561e3829398744a77f6b6c3a78f25437f88eba80`. Record it alongside the environment when reporting a result. See the [run guide](docs/advanced/running-benchmarks.md) for macOS linker troubleshooting and MPI guidance. The repository's Dockerfile still describes the legacy 0.9 environment.

For the container alternative, build the repository image with `docker build -t uw3-benchmarks .` and open JupyterLab with `docker run --rm -p 127.0.0.1:8888:8888 uw3-benchmarks`. Follow the token URL printed by Jupyter. The Dockerfile uses the upstream v3.2.0 image.

### Benchmark catalog

**Migrated** cases have a case directory and numerical pytest checks. **Partial** means a verification variant passed and the named scientific comparison is still pending. See each case README for tested configurations. **Experimental** cases also lack an agreed validation baseline or have unresolved model questions.

| Physics | Benchmark | Geometry | Reference or comparison | Status |
| --- | --- | --- | --- | --- |
| Porous flow | [1D layered Darcy flow](benchmarks/darcy_1d/) | Cartesian; 1D profile in 2D | Piecewise analytical pressure | Migrated |
| Porous flow and heat transport | [Groundwater and thermal coupling](benchmarks/groundwater-heat/) | Cartesian | Analytical Darcy flux and uniform-column temperature | Migrated |
| Heat transport | [Transient diffusion](benchmarks/diffusion/) | Cartesian | Analytical sine-series temperature profile | Migrated |
| Heat transport | [Advecting hot pipe](Working/Cartesian/Ex_AdvDiff-hot_pipe.py) | Cartesian | Independent numerical 1D transport profile | Pending |
| Heat transport | [Rotating cone](benchmarks/rotating-cone/) | Cartesian | Temperature profile, centroid, and heat conservation | Migrated |
| Thermal convection | [Blankenbach SLCN convection](benchmarks/blankenbach-convection/) | Cartesian | Conductive equilibrium; published Nusselt number and velocity | Partial |
| Thermal convection | [King TALA convection](benchmarks/king-compressible-convection/) | Cartesian | Conductive equilibrium; published convection diagnostics | Partial |
| Thermal convection | [King EBA variant](benchmarks/king-compressible-convection/) | Cartesian | Conductive equilibrium; published convection diagnostics | Partial |
| Thermal convection | [King TALA alternate script](benchmarks/king-compressible-convection/) | Cartesian | Entry point to the shared King TALA case | Partial |
| Thermal convection | [Bunge annulus convection](benchmarks/bunge-annulus-convection/) | Annulus | Analytical conduction; Bunge-inspired convection | Partial |
| Thermal convection | [Free-slip boundary experiment](benchmarks/annulus-free-slip/) | Annulus | Fixed-wall verification; moving surface unresolved | Experimental |
| Stokes flow | [SolCx](benchmarks/solcx/) | Cartesian | Analytical SolCx velocity and pressure | Migrated |
| Stokes flow | [Stokes sinker](benchmarks/stokes-sinker/) | Cartesian | Independent bounded-domain, equal-viscosity sinking speed | Migrated; original-contrast reference pending |
| Stokes flow | [Sinking block](benchmarks/sinking-block/) | Cartesian | Independent Fourier reference and direct ASPECT comparison for equal viscosities | Migrated |
| Ice flow | [Ice sheet experiment B](benchmarks/ismip-hom-b/) | Cartesian | Analytical flat-slab flow; Sachau et al. Experiment B | Partial |
| Deformation | [Slab detachment](benchmarks/slab-detachment/) | Cartesian | Initial width, symmetry, and first-step thinning; published curve pending | Partial |
| Deformation | [Spiegelman notch localization](benchmarks/spiegelman-notch/) | Cartesian; Gmsh | Linear initialization; published strain localization | Partial |
| Deformation | [Viscoplastic brick](benchmarks/viscoplastic-brick/) | Cartesian | Analytical linear flux balance; published shear-band angle | Partial |
| Deformation | [Thrust wedge](benchmarks/thrust-wedge/) | Cartesian | Archived UWGeodynamics tutorial variant; yield law and reference unresolved | Experimental |

## Advanced Usage

| Underworld3 branch | Pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [Stable results](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [Development results](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml) |

Stable results use the pinned v3.2.0 release.

See [Running benchmarks](docs/advanced/running-benchmarks.md) for full-resolution runs, refinement studies, MPI testing, and interpreting the Stable and Development checks. Use the case README to find the exact reference, numerical tolerance, and supported configurations.

## Contribute a new benchmark

### 1. Fork the repository and get the demo

Open [UW3-benchmarks on GitHub](https://github.com/gthyagi/UW3-benchmarks) and select **Fork** to create a copy in your account. Replace `YOUR_GITHUB_USERNAME` with your GitHub username and `my_benchmark` with a descriptive name using underscores between words. [GitHub’s forking guide](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo)

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/UW3-benchmarks.git
cd UW3-benchmarks
git switch -c add_my_benchmark
mkdir benchmarks/my_benchmark
git archive HEAD demo/ | tar -xf - --strip-components=1 -C benchmarks/my_benchmark
```

This copies the tracked demo files into your new case, including the example model, inputs, plotting code, and tests. If you prefer to download the files in your browser, open your fork and choose **Code → Download ZIP**. Extract it and open `demo/`. When you’re ready to submit, clone your fork, create the branch as above, and copy your finished folder to `benchmarks/my_benchmark/`. [GitHub’s download guide](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives)

### 2. Develop and test the case locally

Activate the Underworld3 environment from [Getting Started](#getting-started). Use the [Darcy demo](demo/README.md) to learn the workflow, then replace the example scripts, inputs, plots, and assertions with those for your own case. The demo runner and plotting script both reference `benchmarks/darcy_1d/`. Update those references for your model, and update the demo commands and links in the copied README.

- In the case `README.md`, explain what Underworld3 is reproducing, cite the original publication or reference solution, and document the model inputs, run and plot commands, and the expected results and tolerances.
- Put the model in `benchmark_scripts/`, editable parameters in `model_inputs/`, and plotting code in `postprocessing/`. Add a meaningful numerical check in `tests/serial/test_NNNN_description.py`. If the case claims MPI support, add and run a `tests/parallel/ptest_NNNN_description.py` check. Otherwise, document parallel coverage in `tests/parallel/README.md`.
- Run the model and generate the comparison figure using your documented commands. From the repository root, run `python -m pytest -q benchmarks/my_benchmark/tests/serial`. For an MPI test that launches its own ranks, pass its file path explicitly to pytest.
- Keep generated figures, reports, PDFs, and model outputs local under `output/`. Track only `output/README.md` there. Keep `.h5` and `.hdf5` files out of Git and GitHub Actions artifacts.

See the [benchmark guidelines](docs/developer/guides/benchmark-guidelines.md) for numerical test conventions and the [plotting guide](docs/developer/guides/uw-line-diagrams.md) for figures.

### 3. Push your branch and open a pull request

Add your case to the [benchmark catalog](#benchmark-catalog). Stage the case and catalog, then review the staged files. The `-f` command stages only `output/README.md`, which is inside an ignored output directory.

```bash
git add benchmarks/my_benchmark/ README.md
git add -f benchmarks/my_benchmark/output/README.md
git diff --cached --name-status
git commit -m "Add my_benchmark benchmark"
git push -u origin add_my_benchmark
```

On GitHub, open a pull request with `gthyagi/UW3-benchmarks:main` as the **base** and `YOUR_GITHUB_USERNAME/UW3-benchmarks:add_my_benchmark` as the **compare** branch. Include the reference, what you verified, the Underworld3 version, and the test commands and results. Check the PR’s **Checks** tab for the Stable pytest result. If a check fails, push the fix to the same branch to update the PR. First-time contributors may need a maintainer to approve the workflow run. [GitHub’s guide to pull requests from forks](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request-from-a-fork)

Complete the PR template’s new benchmark checklist. Open the **Benchmark submission** job summary for missing files, layout problems, and per-case serial and MPI pytest results. Each new case needs at least one passing serial test. If you supply MPI tests, at least one must pass and any test failure fails the check.

## Developer Documentation

Use the [contributor guide index](docs/developer/index.md) for case layout, reproducible plots, numerical test requirements, and review. The [repository TODO](TODO.md) tracks remaining migrations.
