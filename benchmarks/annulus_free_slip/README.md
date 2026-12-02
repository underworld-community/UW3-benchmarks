# Annulus with a free-slip outer wall

**Experimental.** This is an in-repository test of curved velocity boundary conditions and thermal convection. The original work in progress did not identify a published reference. The geometry and boundary are fixed throughout the simulation. A moving free surface would require an additional kinematic condition and mesh update. The historical filename's `FS` is interpreted here as **free slip**, matching the velocity conditions in the coherent part of the script. The separate scratch experiments on boundary normals and structured PETSc grids are preserved in Git history.

The nondimensional annular radii are 3480/2890 and 6370/2890, with an embedded circle at 5710/2890 marking the starting material interface. The inner wall is hot (temperature 1) and the outer wall is cold (temperature 0). Initial temperature decreases linearly with radius, with the original azimuthal wavenumber-15 perturbation of amplitude 0.02 that vanishes at both walls. The model solves incompressible Stokes flow at Rayleigh number 10⁶ and advances heat by SLCN with nondimensional diffusivity 1.

The inner wall has zero velocity. The outer wall uses the original volume penalty against radial velocity in a thin layer near the exterior. This approximates an impermeable free-slip wall, and the result reports the residual radial speed. For a strict no-slip comparison set `--boundary no-slip` to impose zero velocity at both walls.

```sh
case_dir=benchmarks/annulus_free_slip
python "$case_dir/benchmark_scripts/annulus_free_slip.py" --output "$case_dir/output/annulus-free-slip.csv"
python "$case_dir/postprocessing/plot_annulus_free_slip.py" "$case_dir/output/annulus-free-slip.csv" --output "$case_dir/output/annulus-free-slip.svg"
python -m pytest -q "$case_dir/tests/serial"
```

Open [the model script](benchmark_scripts/annulus_free_slip.py) as a Jupytext notebook to edit and run its input and benchmark cells.
The [original launcher](../../WIP/Annulus/Ex_Convection_FS_Boundary.py) still accepts its command-line options.

The default runs one step with uniform viscosity, giving a quick way to inspect the intended boundary behavior. The original experiment attempted 101 steps and switched to a yielding upper layer after an initial linear solve. The experimental option `--rheology yielding` applies the harmonic combination of the linear viscosity and a strain-rate-based yielding viscosity above the interface, with a viscosity floor of 0.001. A one-step yielding check worked with `--rayleigh 1000 --cell-size 0.2 --boundary no-slip --rheology yielding`. At the historical Rayleigh number 10⁶ with the free-slip penalty, the nonlinear solve stopped with PETSc line-search divergence on v3.2.0. Use `--checkpoint-dir` to advect the initially labelled tracers and save them with the velocity, pressure, and temperature fields. Tracer labels record their starting layer and do not alter the rheology.

The CSV reports the area-weighted bulk RMS speed, the boundary-weighted radial and tangential RMS speeds at the outer wall, the RMS speed on the inner wall, and the area-weighted mean temperature. At Rayleigh number 10³ on a coarser mesh the free-slip regression checks that outer radial RMS speed stays below 15% of outer tangential RMS speed, that there is appreciable tangential motion, and that the inner boundary stays at rest. The no-slip regression checks that both wall velocities vanish. These checks verify the boundary behavior of short linear runs. Long yielding runs and any moving free-surface interpretation remain unvalidated.
