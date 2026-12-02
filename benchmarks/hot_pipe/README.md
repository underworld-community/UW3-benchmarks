# Hot-pipe advection and diffusion

This benchmark checks advection and diffusion of a hot horizontal band in a two-dimensional unit square. Temperature starts at 1 inside the band $0.3 \le y \le 0.7$ and at 0.5 elsewhere. The top and bottom walls stay at 0.5. The side walls have zero normal heat flux. The velocity is constant and vertical, so the exact solution is independent of the horizontal coordinate.

This is a verification case defined in this repository. The original script compared against a finite-difference profile, advected by shifting its plotting coordinates. Here the reference solves the same boundary-value problem at the same sample positions. With $\theta=T-0.5$ and $\theta=e^{ay-\kappa a^2t}w$, where $a=V/(2\kappa)$, the equation for $w$ is pure diffusion on $[0,1]$ with zero wall values. The script integrates the initial transformed band against sine modes and evolves each mode independently.

The model retains the original SLCN method and cubic temperature interpolation on quadrilateral cells. It starts with a 32-by-32 mesh for a shorter run. Use `--resolution 64` for the original mesh density. The default velocity is fixed at 1/64 so changing the mesh resolution does not change the physical problem. Twenty timesteps advance the case to $t=0.02$, giving a visible comparison instead of the original single step. The reference applies to positive diffusivity and supports zero velocity for a diffusion-only run.

```sh
case_dir=benchmarks/hot_pipe
python "$case_dir/benchmark_scripts/hot_pipe.py" --output "$case_dir/output/hot-pipe-profile.csv"
python "$case_dir/postprocessing/plot_hot_pipe.py" "$case_dir/output/hot-pipe-profile.csv" --output "$case_dir/output/hot-pipe-profile.svg"
python -m pytest -q "$case_dir/tests/serial"
```

Open [the model script](benchmark_scripts/hot_pipe.py) as a Jupytext notebook to edit and run its input and benchmark cells.
The [original launcher](../../Working/Cartesian/Ex_AdvDiff-hot_pipe.py) still accepts its command-line options.

The CSV contains the numerical and analytical temperatures along the vertical centreline. The serial regression case uses a coarser mesh, a higher velocity, and a lower diffusivity so the result is sensitive to both terms in the equation. It requires a maximum pointwise temperature error at most 0.035 and checks that the temperature peak moves upward. The complete example and the regression both use the same solver.
