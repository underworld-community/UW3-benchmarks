# Plotting and line diagrams

Use the [Underworld3 line-diagram guide](https://github.com/underworldcode/underworld3/blob/f732c63bd5684bea4e5da00fb0700ca8e250b18d/docs/developer/guides/uw-line-diagrams.md) for upstream advice on visual style and tool choice. The link is pinned to the last source revision reviewed for this repository. The [development version](https://github.com/underworldcode/underworld3/blob/development/docs/developer/guides/uw-line-diagrams.md) may have newer guidance.

For a benchmark comparison:

- Generate the figure from the model's saved metrics and a documented reference. Keep those inputs separate so readers can tell which values are measured and which are expected.
- Label axes with the measured quantity and units. Use labels or line styles as well as color to distinguish numerical and reference curves. Show where and when quantities were sampled in the caption or case README.
- Include the exact regeneration command. For a convergence plot, identify the refinement parameter and error metric and label any reference slope.
- Keep plotting optional during tests. Run the fast numerical check without a display or generated figure.

The local notes above are original to this repository. A copy of the upstream file is pending confirmation of the license for its path under `docs/developer/guides/`. The [upstream license](https://github.com/underworldcode/underworld3/blob/f732c63bd5684bea4e5da00fb0700ca8e250b18d/LICENSE.md) describes documentation licensing and names a different directory.
