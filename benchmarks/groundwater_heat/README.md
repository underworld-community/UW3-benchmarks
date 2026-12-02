# Groundwater flow and steady heat transport

This repository verification case couples pressure-driven Darcy flow to steady advection and diffusion of temperature. The nondimensional box is `[0, 4] × [-1, 0]`. Pressure and temperature are 1 at the bottom and 0 at the top. Side fluxes and gravity are zero. The original material setup has permeability 100 for `x ≤ 1` and `0.0001` elsewhere. Thermal diffusivity is 1.

The pressure solution is exactly `p=-y`, so Darcy's law gives upward flux equal to the local permeability. The temperature solves `∇²T = u · ∇T`, using the projected Darcy velocity. With spatially uniform vertical velocity `q`, the exact temperature is `expm1(q y) / expm1(-q)`, the solution to `T'' = q T'` with the prescribed wall temperatures. For the two-material model this expression gives the 1D limits if lateral conduction is omitted. The high- and low-permeability regions are thermally coupled in the 2D solution, so their full profiles need not match those limits.

The v3.2.0 version uses a quadrilateral mesh aligned with the material interface, replacing the legacy unstructured mesh. The rectangular geometry, material contrast, and governing equations are retained. The `--uniform` variant isolates coupling against an exact thermal result.

```sh
case_dir=benchmarks/groundwater_heat
python "$case_dir/benchmark_scripts/groundwater_heat.py" --output "$case_dir/output/groundwater-heat.csv"
python "$case_dir/postprocessing/plot_groundwater_heat.py" "$case_dir/output/groundwater-heat.csv" --output "$case_dir/output/groundwater-heat.svg"
python -m pytest -q "$case_dir/tests/serial"
```

Open [the model script](benchmark_scripts/groundwater_heat.py) as a Jupytext notebook to edit and run its input and benchmark cells.
The [original launcher](../../Working/Cartesian/Ex_GW+temp_Coupling_benchmark.py) still accepts its command-line options.

The test samples (x=0.5) and (x=3.5) at 97 interior depths per column. The uniform case checks temperature to absolute error 0.0002 and vertical Darcy flux to 0.5% relative error. The two-material case verifies vertical flux to 1% relative error in both columns, the nearly conductive profile far from the interface to absolute temperature error 0.001, and temperatures above 0.99 around the center of the high-permeability column. The CSV reports flux directly from the pressure gradient as well as the projected flux used by the heat solver.
