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
python benchmarks/sinking_block/benchmark_scripts/sinking_block_model.py --variant legacy --resolution 10 20 40 101 --output benchmarks/sinking_block/output/legacy.csv
python benchmarks/sinking_block/benchmark_scripts/sinking_block_model.py --variant aspect --resolution 8 16 32 64 --output benchmarks/sinking_block/output/aspect.csv
python benchmarks/sinking_block/postprocessing/sinking_block_plot.py benchmarks/sinking_block/output/refinement.png benchmarks/sinking_block/output/legacy.csv benchmarks/sinking_block/output/aspect.csv
python -m pytest -q benchmarks/sinking_block/tests/serial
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

The [first direct comparison run](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46820629717) used ASPECT 3.2.0-pre at source commit `30eb77ee5da186137d436dbad35c6cb3cab64b69`. Underworld3 used v3.2.0 at `561e3829398744a77f6b6c3a78f25437f88eba80`. Both runs use the equal-viscosity ASPECT geometry above. The Fourier reference is −3.96534906598 × 10⁻¹⁰ m/s.

| Cells per side | Underworld3 center velocity (m/s) | ASPECT center velocity (m/s, as printed) |
| ---: | ---: | ---: |
| 32 | −3.96536081807 × 10⁻¹⁰ | −3.96528 × 10⁻¹⁰ |
| 64 | −3.96534992169 × 10⁻¹⁰ | −3.96535 × 10⁻¹⁰ |

The measured center velocities agree within 0.003% on both meshes. At 64 cells the reported ASPECT precision limits a finer comparison.

Run **Sinking-block ASPECT comparison**
from the GitHub Actions tab. This manual workflow runs the official
`ghcr.io/geodynamics/aspect` image by digest and records the packaged binary
version and source commit in its log. The image build clones ASPECT during
the image build, so the image tag alone does not identify the source commit.
The workflow compiles the benchmark plugin from the source bundled with the
binary. [ASPECT image build](https://github.com/geodynamics/aspect/blob/v3.1.0/contrib/docker/docker/Dockerfile)

The script extends the packaged
[shared benchmark input](https://github.com/geodynamics/aspect/blob/v3.1.0/benchmarks/sinking_block/blank.prm)
with `eta1 = eta2 = 1e21`, `rho1 = 3200`, `rho2 = 3232`, `method = 0`,
and global refinement levels 5 and 6 (32 and 64 cells per side). It measures
signed vertical velocity at `(256e3, 384e3)` m at time zero in m/s. Both
values must be negative and within 1% of the independently computed Fourier
velocity above. The 1% bound is an initial cross-code check that allows for
the different finite-element degrees between the ASPECT and Underworld3
models. Check the reported refinement results before interpreting a small
difference between the codes. The workflow posts both measurements and
stores the CSV and full log as an artifact.

To run the same comparison locally, use a working Docker installation with
Linux amd64 support and several GB of free space for the image and build:

```bash
image=ghcr.io/geodynamics/aspect@sha256:dab9d2aaed59782cc9e5b12a10a04c5f65f15c04db7764a2d2a4aa938910892a
docker run --rm --platform linux/amd64 --network none \
  --mount "type=bind,source=$(pwd)/benchmarks/sinking_block/benchmark_scripts/aspect_compare.sh,target=/tmp/aspect_compare.sh,readonly" \
  "$image" bash /tmp/aspect_compare.sh
```
