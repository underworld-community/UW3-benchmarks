# Transient diffusion of a warm strip

This case verifies the transient heat equation on a nondimensional unit square. The initial temperature is 1 for `0.4 < y < 0.6` and 0.5 outside the strip. The top and bottom stay at 0.5, the side flux is zero, and thermal diffusivity is 1. At finite-element nodes exactly on a strip edge, the initial value is 0.75.

The exact solution depends only on depth. Subtract the 0.5 background and expand the initial excess temperature in the sine modes of the interval [0, 1]. Mode `n` has amplitude `[cos(0.4 nπ) − cos(0.6 nπ)]/(nπ)` at time zero and decays by `exp(−(nπ)²t)`. This is a repository verification case. The analytical reference replaces the legacy 1D finite-difference calculation.

The Underworld3 model uses degree-four temperatures and the public transient diffusion solver with fully implicit flux and backward Euler time stepping. The legacy script intended to average the current and previous flux but used the current expression for both. The explicit choice here avoids that ambiguity and the numerical solution is checked against the independent sine series at a fixed time.

From the repository root in the supported Underworld3 environment:

```sh
case_dir=benchmarks/diffusion
python "$case_dir/benchmark_scripts/diffusion_model.py" --resolution 20 --output "$case_dir/output/diffusion-profile.csv"
python "$case_dir/postprocessing/plot_diffusion.py" "$case_dir/output/diffusion-profile.csv" --output "$case_dir/output/diffusion-profile.svg"
python -m pytest -q "$case_dir/tests/serial"
```

Open [the model script](benchmark_scripts/diffusion_model.py) as a Jupytext notebook to edit and run its input and benchmark cells.
The [original launcher](../../Working/Cartesian/Ex_Diffusion_benchmark.py) still accepts its command-line options.

The test compares 99 interior points at `x=0.5` after 20 equal steps to `t=0.005`, with an absolute tolerance of 0.005 in temperature. The v3.2.0 reference run had a maximum error of 0.00297. For refinement, vary both `--resolution` and `--steps` while keeping `--time` fixed.
