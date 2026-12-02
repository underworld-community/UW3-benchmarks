# Benchmark catalog

See the [live test badges and workflow reports](../README.md#test-results) for the latest Stable and Development serial suites. Each run summary lists pytest results per case.

**Migrated** cases have a case directory and numerical pytest checks. **Partial** means a verification variant passed and the named scientific comparison is still pending. See each case README for tested configurations. **Experimental** cases also lack an agreed validation baseline or have unresolved model questions.

| Physics | Benchmark | Geometry | Reference or comparison | Status |
| --- | --- | --- | --- | --- |
| Porous flow | [1D layered Darcy flow](../benchmarks/darcy_1d/) | Cartesian; 1D profile in 2D | Piecewise analytical pressure | Migrated |
| Porous flow and heat transport | [Groundwater and thermal coupling](../benchmarks/groundwater-heat/) | Cartesian | Analytical Darcy flux and uniform-column temperature | Migrated |
| Heat transport | [Transient diffusion](../benchmarks/diffusion/) | Cartesian | Analytical sine-series temperature profile | Migrated |
| Heat transport | [Advecting hot pipe](../Working/Cartesian/Ex_AdvDiff-hot_pipe.py) | Cartesian | Independent numerical 1D transport profile | Pending |
| Heat transport | [Rotating cone](../benchmarks/rotating-cone/) | Cartesian | Temperature profile, centroid, and heat conservation | Migrated |
| Thermal convection | [Blankenbach SLCN convection](../benchmarks/blankenbach-convection/) | Cartesian | Conductive equilibrium; published Nusselt number and velocity | Partial |
| Thermal convection | [King TALA convection](../benchmarks/king-compressible-convection/) | Cartesian | Conductive equilibrium; published convection diagnostics | Partial |
| Thermal convection | [King EBA variant](../benchmarks/king-compressible-convection/) | Cartesian | Conductive equilibrium; published convection diagnostics | Partial |
| Thermal convection | [King TALA alternate script](../benchmarks/king-compressible-convection/) | Cartesian | Entry point to the shared King TALA case | Partial |
| Thermal convection | [Bunge annulus convection](../benchmarks/bunge-annulus-convection/) | Annulus | Analytical conduction; Bunge-inspired convection | Partial |
| Thermal convection | [Free-slip boundary experiment](../benchmarks/annulus-free-slip/) | Annulus | Fixed-wall verification; moving surface unresolved | Experimental |
| Stokes flow | [SolCx](../benchmarks/solcx/) | Cartesian | Analytical SolCx velocity and pressure | Migrated |
| Stokes flow | [Stokes sinker](../benchmarks/stokes-sinker/) | Cartesian | Independent bounded-domain, equal-viscosity sinking speed | Migrated; original-contrast reference pending |
| Stokes flow | [Sinking block](../benchmarks/sinking-block/) | Cartesian | Independent Fourier reference and direct ASPECT comparison for equal viscosities | Migrated |
| Ice flow | [Ice sheet experiment B](../benchmarks/ismip-hom-b/) | Cartesian | Analytical flat-slab flow; Sachau et al. Experiment B | Partial |
| Deformation | [Slab detachment](../benchmarks/slab-detachment/) | Cartesian | Initial width, symmetry, and first-step thinning; published curve pending | Partial |
| Deformation | [Spiegelman notch localization](../benchmarks/spiegelman-notch/) | Cartesian; Gmsh | Linear initialization; published strain localization | Partial |
| Deformation | [Viscoplastic brick](../benchmarks/viscoplastic-brick/) | Cartesian | Analytical linear flux balance; published shear-band angle | Partial |
| Deformation | [Thrust wedge](../benchmarks/thrust-wedge/) | Cartesian | Archived UWGeodynamics tutorial variant; yield law and reference unresolved | Experimental |
