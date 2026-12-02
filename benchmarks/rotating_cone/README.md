# Rotating cosine hill

This case tests transport of an off-centre cosine hill under rigid rotation. The model uses the cosine-hill initial condition described in J. Donea and A. Huerta, *Finite Element Methods for Flow Problems* (2003), and the [Underworld2 cosine-hill benchmark](https://github.com/underworldcode/underworld2/blob/master/docs/test/2DCosineHillAdvection.ipynb). The initial hill is centred at $(1/6,1/6)$, has radius 0.2, and sits inside the square $[-0.5,0.5]^2$. The walls are held at zero temperature. The prescribed velocity is $(-y,x)$, which gives one counterclockwise revolution in $2\pi$ time units.

The original script described a full revolution at Péclet number $10^6$, but its defaults ran one step with diffusivity 1. This version uses diffusivity $10^{-6}$ and completes a full turn by default. The characteristic speed and length used to quote the Péclet number are both 1. The model retains the triangular mesh and SLCN transport. It uses quadratic temperature interpolation to reduce numerical spreading over repeated interpolation steps. Use `--degree 1` to select the original linear interpolation.

The independent reference rotates the initial field analytically by the elapsed angle. This is exact for **zero diffusivity**. For the numerical model it is a high-Péclet comparison that measures numerical error together with the small physical diffusion over one turn.

```sh
case_dir=benchmarks/rotating_cone
python "$case_dir/benchmark_scripts/rotating_cone.py" --output "$case_dir/output/rotating-cone.csv"
python "$case_dir/postprocessing/plot_rotating_cone.py" "$case_dir/output/rotating-cone.csv" --output "$case_dir/output/rotating-cone.svg"
python -m pytest -q "$case_dir/tests/serial"
```

Open [the model script](benchmark_scripts/rotating_cone.py) as a Jupytext notebook to edit and run its input and benchmark cells.
The [original launcher](../../Working/Cartesian/Ex_AdvDiff_rotatingCone.py) still accepts its command-line options.

The CSV holds both temperatures on the same square sampling grid. The plot shows both fields and their difference. The serial regression runs a quarter turn on a coarser mesh so it can check phase and shape with fewer steps. It requires a relative sampled L2 error below 0.15, total sampled heat within 7% of the reference, and each centroid coordinate within 0.01. Use `--resolution` and `--max-dt` to investigate the effects of spatial and temporal refinement.
