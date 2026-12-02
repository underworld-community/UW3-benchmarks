# Thrust wedge

**Experimental.** The [archived Underworld3 script](benchmark_scripts/thrust_wedge.py)
adapts the [Underworld2 thrust wedge tutorial](https://github.com/underworldcode/underworld2/blob/main/docs/UWGeodynamics/tutorials/Tutorial_10_Thrust_Wedges.ipynb).
It models shortening of layers above a driven base, using tracers to track the
surface. It lacks a validated quantitative comparison for Underworld3 v3.2.0.
The original path remains a [launcher](../../WIP/Cartesian/Ex_thrustWedge.py).

Before migrating the case, establish the intended cohesion and friction
weakening law. The legacy model takes the tangent of the friction angle,
interpolates it with strain, and uses the result as an argument to sine and
cosine. It also blends a yield stress directly with a viscosity. Confirm the
intended angle representation and the strain-rate factor that converts yield
stress to an effective viscosity. For a port of the Underworld2 tutorial,
its [constitutive-law reference](https://underworld2.readthedocs.io/en/v2.17.3/UWGeoUserGuide.html#plasticity)
distinguishes the friction coefficient from the angle and divides yield
stress by twice the strain-rate invariant. The port should also specify the
pressure used for yielding, the zero-strain-rate regularization, and the
choice of minimum or harmonic mixing. These choices affect the locations of
thrusts and the shape of the wedge.

The v3.2.0 port also needs to use `uw.constitutive_models`, remove or update
the unused Darcy initialization with its old `solver_name` keyword, use
`uw.function.evaluate` in place of the removed `uw.function.evalf`, and
make plotting optional. The archived model creates a separate directory for
each run and requires a new directory when `--output` is supplied. Agree on
a reference observable and test, such as
wedge slope or thrust locations at a specified amount of shortening, before
including this case in routine CI.
