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

## Developer Documentation

Use the [contributor guide index](docs/developer/index.md) for case layout, reproducible plots, numerical test requirements, and review. The [repository TODO](TODO.md) tracks remaining migrations.
