# Stokes sinker

The original case is a dense circular inclusion settling in a bounded,
two-dimensional Stokes flow. All quantities are nondimensional. The box spans
x = −1 to 1 and y = 0 to 1, with free-slip walls. The disk has radius 0.1
and starts at (0, 0.7). Densities are 1 outside and 10 inside, and gravity is
(0, −1). Underworld3 solves the incompressible Stokes equations with Q2
velocity and continuous Q1 pressure. It represents both materials with an
index particle swarm and advects the materials and a center tracer after
each solve. The default is the original 128 × 128 mesh and one step.

The [Underworld2 Stokes sinker example](https://github.com/underworldcode/underworld2/blob/master/docs/examples/04_StokesSinker.ipynb)
is the predecessor cited in the original script. Its familiar sinking law
for a three-dimensional rigid sphere in an unbounded fluid is a different
problem from the disk with bounded walls and a finite viscosity contrast
here. [Stokes flow about a sphere](https://media.library.caltech.edu/CaltechBOOK%3A1995.001/chap5.htm)

- **Legacy.** Viscosities are 1 outside and 10 inside. The test checks that
  the center sinks and respects left-right reflection symmetry. There is
  no independently verified absolute settling speed for this viscosity
  contrast.
- **Equal-viscosity verification.** Both viscosities are 1. All other
  initial and boundary conditions are the same. An independent Fourier
  solution supplies the initial vertical center velocity for this variant.

## Run, test, and plot

From the repository root, in the Underworld3 runtime environment:

```bash
python benchmarks/stokes_sinker/benchmark_scripts/stokes_sinker_model.py --output benchmarks/stokes_sinker/output/legacy.csv
python benchmarks/stokes_sinker/benchmark_scripts/stokes_sinker_model.py --variant equal-viscosity --resolution 24 --output benchmarks/stokes_sinker/output/verification.csv
python benchmarks/stokes_sinker/postprocessing/stokes_sinker_plot.py benchmarks/stokes_sinker/output/verification.csv benchmarks/stokes_sinker/output/verification.png
python -m pytest -q benchmarks/stokes_sinker/tests/serial
```

The legacy script path also runs the migrated case. Use `--steps` to
continue beyond the first advective step. The CSV records the tracer
position and velocity before advection and its new position after the
step. The reference applies at time zero, while the inclusion is still
circular and centered at its initial position.

## Numerical verification

For uniform viscosity, the streamfunction satisfies a forced biharmonic
equation obtained by curling the Stokes momentum equation. A double sine
expansion enforces free slip on the box. The Fourier coefficient of the
disk load is computed from its exact disk integral using the Bessel
function J₁. The reference uses 512 modes per direction. Doubling this
cutoff changes the velocity by less than 2 × 10⁻⁶ relative.

In a serial Underworld3 v3.2.0 run on a 24 × 24 mesh, the equal-viscosity
center velocity was −0.0367329 versus the Fourier result −0.0364623, a
relative error of 0.74%. The fast test allows 3% to account for the curve
being represented by particles on a coarse grid. At the same resolution,
the legacy center velocity was −0.0265653 and its height fell from 0.7 to
0.652393. The legacy test limits the horizontal center velocity to 0.1%
of the vertical speed and the horizontal drift after one step to 0.0001
in a domain two units wide.

At the original 128 × 128 resolution, the legacy run measured −0.027014
initial vertical velocity and a final tracer height of 0.691268 after one
step. The timestep is based on mesh size and flow speed.
