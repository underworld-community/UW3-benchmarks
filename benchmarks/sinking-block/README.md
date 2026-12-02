# Sinking-block Stokes benchmark

This case measures the initial vertical velocity at the center of a dense
square block in a square, two-dimensional domain. Both materials have
viscosity 10²¹ Pa s. The surrounding material has density 3200 kg/m³. The
Stokes flow is incompressible, the acceleration is downward, and all four
walls are free slip. The model solves once, before the block moves. The CSV
records the signed vertical velocity in m/s. Sinking gives a negative value.

| Variant | Box | Block | Center (x, y) | Block density | Gravity |
|---|---:|---:|---:|---:|---:|
| `legacy` | 500 km | 100 km | (250, 400) km | 3300 kg/m³ | 9.81 m/s² |
| `aspect` | 512 km | 128 km | (256, 384) km | 3232 kg/m³ | 10 m/s² |

The legacy variant preserves the original marker-based material assignment,
with an Underworld3 v3.2.0 index swarm and three as the swarm fill parameter.
Its default resolution remains 101 cells per side. The ASPECT variant uses a
piecewise material indicator with a cell-aligned block and defaults to 32
cells per side. Both use Q3 velocity, Q2 pressure, and quadrature degree 3.

The `aspect` variant matches the geometry, gravity, and diagnostic of the
[ASPECT sinking block benchmark](https://aspect-documentation.readthedocs.io/en/v3.1.0/user/benchmarks/benchmarks/sinking_block/doc/sinking_block.html).
It selects one equal-viscosity case so there is an independent analytical
reference. It is not the ASPECT standalone input's viscosity-contrast case.
The benchmarks in ASPECT trace back to [Gerya (2010)](https://doi.org/10.1017/CBO9780511809101) and
[Thieulot (2011)](https://doi.org/10.1016/j.pepi.2011.06.011).

## Run and plot

From the repository root, in the Underworld3 runtime environment:

```bash
python benchmarks/sinking-block/sinking_block_model.py --variant legacy --resolution 10 20 40 101 --output output/sinking-block/legacy.csv
python benchmarks/sinking-block/sinking_block_model.py --variant aspect --resolution 8 16 32 64 --output output/sinking-block/aspect.csv
python benchmarks/sinking-block/sinking_block_plot.py output/sinking-block/refinement.png output/sinking-block/legacy.csv output/sinking-block/aspect.csv
python -m pytest -q benchmarks/sinking-block
```

The legacy script location under `Working/Cartesian/` also runs the
benchmark. The two curves use different physical parameters. Each curve
should be compared with its own reference line.

## Reference and validation

The independent reference uses a streamfunction ψ with
`(uₓ, uᵧ) = (∂ᵧψ, −∂ₓψ)`. Taking the curl of the constant-viscosity Stokes
equations gives a forced biharmonic equation. The uniform background force
drops out. A double sine expansion on the square enforces impermeability
and free slip. Each coefficient follows from the integral of the square
block's indicator and the biharmonic eigenvalue. The reference sums 1024
modes along each axis. Increasing from 512 to 1024 changes the center speed
by less than 3 × 10⁻⁷ in relative terms for either variant. The result
supersedes the previous unbounded spherical-sinker formula, which describes
a different geometry.

Underworld3 v3.2.0 serial measurements:

| Variant | Fourier reference (m/s) | Fast check cells per side | Fast check relative error |
|---|---:|---:|---:|
| `legacy` | −8.202376 × 10⁻¹⁰ | 10 | 5.0 × 10⁻⁴ |
| `aspect` | −3.965349 × 10⁻¹⁰ | 8 | 5.5 × 10⁻⁴ |

Pytest requires downward velocity and less than 0.2% relative error for
both small, interface-aligned cases. The aligned sequences reduce the error
as the mesh is refined. The legacy 101-cell default does not align the block
edges and gives about 1.1% relative error with the swarm representation. Use
multiples of 10 for an aligned legacy refinement sequence.

## Reproduce the ASPECT comparison

A direct ASPECT run is pending. To generate a matching ASPECT result,
start from the [ASPECT v3.1.0 sinking-block input](https://github.com/geodynamics/aspect/blob/v3.1.0/benchmarks/sinking_block/sinking_block.prm)
with the benchmark plugin built as described in the
[ASPECT case documentation](https://github.com/geodynamics/aspect/tree/v3.1.0/benchmarks/sinking_block).
Set `eta2 = 1e21` and `rho2 = 3232`, retain `method = 0`, and add the
`point values` postprocessor with evaluation point `256e3,384e3`, as in
[the shared input](https://github.com/geodynamics/aspect/blob/v3.1.0/benchmarks/sinking_block/blank.prm).
At global refinement 5, compare the magnitude of the vertical component in
`point_values.txt` with the 32-cell Underworld3 result and the Fourier
reference. The two codes use different finite-element degrees, so repeat
at higher resolution before interpreting discrepancies.
