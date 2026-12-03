# Benchmark catalog

Start with the [self-contained Darcy demo](../benchmarks/demo/README.md) to run a worked example or create a new case.

See the [live test badges and workflow reports](../README.md#test-results) for the latest Stable and Development serial suites. Each run summary lists pytest results per case.

**Migrated** describes the case layout and existing numerical checks.
**Partial** means an earlier verification variant passed and a scientific
comparison is still pending. **Experimental** marks cases with unresolved
model questions or baselines. These labels describe historical coverage. See
the test status below for the current scripts.

## Current test status

Darcy and SolCx passed targeted serial and MPI checks on the draft PR.
The restored notebook scripts for the cases below need their serial test
entry points reconnected. The existing tests record the numerical comparisons
to preserve when contributors update their cases.

| Cases | Test entry points to reconnect |
| --- | --- |
| Annulus free slip, Blankenbach convection, diffusion, groundwater heat, hot pipe, ISMIP-HOM B, King convection, rotating cone, sinking block, Stokes sinker | `solve` |
| Bunge annulus convection | `simulate`, `conduction_error` |
| Slab detachment | `run_slab` |
| Spiegelman notch | `solve_notch` |
| Viscoplastic brick | `solve_brick` |

The archived thrust-wedge case still needs an agreed quantitative reference.

## Cases

| Physics | Benchmark | Geometry | Reference or comparison | Status |
| --- | --- | --- | --- | --- |
| Porous flow | [1D layered Darcy flow](../benchmarks/darcy_1d/) | Cartesian; 1D profile in 2D | Piecewise analytical pressure | Migrated |
| Porous flow and heat transport | [Groundwater and thermal coupling](../benchmarks/groundwater_heat/) | Cartesian | Analytical Darcy flux and uniform-column temperature | Migrated |
| Heat transport | [Transient diffusion](../benchmarks/diffusion/) | Cartesian | Analytical sine-series temperature profile | Migrated |
| Heat transport | [Advecting hot pipe](../benchmarks/hot_pipe/) | Cartesian | Analytical finite-interval advection–diffusion profile | Migrated |
| Heat transport | [Rotating cone](../benchmarks/rotating_cone/) | Cartesian | Temperature profile, centroid, and heat conservation | Migrated |
| Thermal convection | [Blankenbach SLCN convection](../benchmarks/blankenbach_convection/) | Cartesian | Conductive equilibrium; published Nusselt number and velocity | Partial |
| Thermal convection | [King TALA convection](../benchmarks/king_compressible_convection/) | Cartesian | Conductive equilibrium; published convection diagnostics | Partial |
| Thermal convection | [King EBA variant](../benchmarks/king_compressible_convection/) | Cartesian | Conductive equilibrium; published convection diagnostics | Partial |
| Thermal convection | [King TALA alternate script](../benchmarks/king_compressible_convection/) | Cartesian | Entry point to the shared King TALA case | Partial |
| Thermal convection | [Bunge annulus convection](../benchmarks/bunge_annulus_convection/) | Annulus | Analytical conduction; Bunge-inspired convection | Partial |
| Thermal convection | [Free-slip boundary experiment](../benchmarks/annulus_free_slip/) | Annulus | Fixed-wall verification; moving surface unresolved | Experimental |
| Stokes flow | [SolCx](../benchmarks/solcx/) | Cartesian | Analytical SolCx velocity and pressure | Migrated |
| Stokes flow | [Stokes sinker](../benchmarks/stokes_sinker/) | Cartesian | Independent bounded-domain, equal-viscosity sinking speed | Migrated; original-contrast reference pending |
| Stokes flow | [Sinking block](../benchmarks/sinking_block/) | Cartesian | Independent Fourier reference and direct ASPECT comparison for equal viscosities | Migrated |
| Ice flow | [Ice sheet experiment B](../benchmarks/ismip_hom_b/) | Cartesian | Analytical flat-slab flow; Sachau et al. Experiment B | Partial |
| Deformation | [Slab detachment](../benchmarks/slab_detachment/) | Cartesian | Initial width, symmetry, and first-step thinning; published curve pending | Partial |
| Deformation | [Spiegelman notch localization](../benchmarks/spiegelman_notch/) | Cartesian; Gmsh | Linear initialization; published strain localization | Partial |
| Deformation | [Viscoplastic brick](../benchmarks/viscoplastic_brick/) | Cartesian | Analytical linear flux balance; published shear-band angle | Partial |
| Deformation | [Thrust wedge](../benchmarks/thrust_wedge/) | Cartesian | Archived UWGeodynamics tutorial variant; yield law and reference unresolved | Experimental |
