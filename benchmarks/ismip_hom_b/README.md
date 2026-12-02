# ISMIP-HOM Experiment B

**Status.** The migrated port runs in Underworld3 v3.2.0. The nonlinear,
sinusoidal-bed result still needs validation against the published experiment.
A flat two-layer Newtonian variant has an independent reference and a fast check.

[Pattyn et al. (2008)](https://doi.org/10.5194/tc-2-95-2008) defined the
ISMIP-HOM benchmark suite. [Sachau et al. (2022), sections 3.1, 4, and 6.1](https://doi.org/10.5194/gmd-15-8749-2022)
studied the two-dimensional Experiment B with Underworld. The problem uses
a mean ice thickness of 1000 m, a bed undulation of 500 m, a surface slope
of 0.5°, and wavelengths of 5, 10, 20, 40, 80, and 160 km. The comparison
reports horizontal surface velocity and basal shear stress along the bed.

## Model variants

- **`experiment-b`.** This port uses a rectangular hull with an ice–rock
  interface, Q2 velocity and Q1 pressure, an index swarm, and a Newtonian
  rock viscosity of 10¹⁹ Pa s. It solves first at constant viscosity, then
  restarts with Glen ice rheology. In the ice, the exponent is 3 and the flow
  factor is 10⁻¹⁶ Pa⁻³ yr⁻¹. The viscosity calculation converts this law
  explicitly to Pa s, then applies the previous port's viscosity bounds of
  10¹⁰ and 10¹⁵ Pa s. Mesh modes `rectangular`, `structured`, and
  `fitted` follow the three types described by Sachau et al. The adapted
  modes compute vertex coordinates from each vertex position so that they
  can be built without depending on mesh storage order. The structured
  mode primes the nonlinear solve by ramping from Newtonian ice to Glen
  rheology. Its final equation is the same as in the other modes.
- **`flat-newtonian`.** The bed undulation is removed, the ice viscosity
  is 10¹⁴ Pa s, and the exact developed velocity is imposed at the box
  ends. The reference is the one-dimensional balance for two layers with
  no slip at the bottom, continuity of velocity and shear stress at the
  interface, and zero shear stress at the top.

The nonlinear port retains the original slope-parallel body force, fixed
bottom, and natural lateral boundaries. Sachau et al. used periodic lateral
boundaries for Experiment B. The differences in forcing, lateral boundaries,
discretization, mesh adaptation, and viscosity bounds must be taken into
account before comparing against the paper. This case does not yet reproduce
the published nonlinear results.

## Run and plot

From the repository root, in the Underworld3 runtime environment:

```bash
python benchmarks/ismip_hom_b/benchmark_scripts/ismip_hom_b_model.py --wavelength-km 5 --resolution 32 16 --output benchmarks/ismip_hom_b/output/nonlinear.csv
python benchmarks/ismip_hom_b/benchmark_scripts/ismip_hom_b_model.py --variant flat-newtonian --resolution 8 8 --output benchmarks/ismip_hom_b/output/flat.csv
python benchmarks/ismip_hom_b/postprocessing/ismip_hom_b_plot.py benchmarks/ismip_hom_b/output/flat.csv benchmarks/ismip_hom_b/output/flat.png
python -m pytest -q benchmarks/ismip_hom_b/tests/serial
```

With no flags, the nonlinear port uses the fitted mesh, 5 km wavelength,
and 160 × 64 cells, as in the legacy script. The previous script path still
works and accepts the original positional wavelength index (0 = 160 km,
5 = 5 km). The flat verification always uses a rectangular mesh. Outputs are
profiles over 5%–95% of the wavelength to avoid corner effects, sampled
1 mm below the surface and 1 mm above the bed. Basal shear is the Cartesian
xy stress component.

## Numerical verification

For the flat case, let b be rock thickness, H be ice thickness, and
Fᵣ and Fᵢ be the downslope body force per unit volume in the rock and ice.
The basal shear is FᵢH. Integrating shear stress divided by the local
viscosity from the no-slip bottom gives the surface speed:

```text
u_surface = (Fᵣ b²/2 + Fᵢ H b)/ηᵣ + Fᵢ H²/(2ηᵢ).
```

At 5 km wavelength and 8 × 8 cells, the tagged runtime reproduces the
analytical speed of 12.2843 m/year to the shown precision. The computed
shear stress is 77.9288 kPa versus the analytical 77.9027 kPa (0.034%
relative error). The fast test allows 0.05% for surface speed and 0.10%
for shear stress, leaving margin for stress recovery and solver variation.

At 5 km the nonlinear port completed with a fitted 32 × 16 mesh and the
original fitted 160 × 64 resolution, as well as rectangular 16 × 8 and
structured 32 × 16 runs. The full fitted case produced surface speeds of
11.68–17.94 m/year. These runs verify compatibility with Underworld3
v3.2.0. Validation against the published profiles remains pending.
