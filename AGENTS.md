# Agent instructions for Underworld3 benchmarks

Read [the benchmark guidelines](docs/developer/guides/benchmark-guidelines.md) before editing a case. Read the case README, the relevant source publication, and the [TODO](TODO.md). Inspect the working tree and overlapping work before editing. Keep changes scoped to the case and preserve unrelated edits.

- Use the latest stable Underworld3 release for routine local checks and upstream `development` for compatibility checks. To reproduce a CI result, use the revision recorded in that run. Verify the imported package version and path before testing. Inspect the API at the tested revision for solver changes.
- Keep migrated cases in `benchmarks/<benchmark_name>/` with their README, inputs, reference values, plot commands, and tests. Keep the tutorial self-contained in `benchmarks/demo/` and shared guidance in `docs/`.
- Preserve the scientific setup. Document the reason and evidence for changes to equations, material laws, initial and boundary conditions, measured quantities, reference values, or tolerances. A solver migration alone does not justify those changes.
- Add or update a named numerical pytest for every benchmark you touch. Exercise the same model used in the documented run. Use an independent analytical or published reference and a justified tolerance. Keep the fast check headless and exercise expensive refinement or MPI runs separately.
- From the benchmark root in the active Underworld3 environment, run a single case with `python -m pytest -q benchmarks/darcy_1d` or the fast suite with `python -m pytest -q benchmarks`. Report the exact Underworld3 commit SHA, the release tag when applicable, the commands, the results, and any checks still pending.
- Use [the plotting guide](docs/developer/guides/uw-line-diagrams.md) for figures. Read the numerical output when plotting and keep generated results out of version control unless they are intentional reference data.
- For CI changes, follow [the workflow safeguards](docs/developer/guides/benchmark-guidelines.md#continuous-integration). Stable and Development refer to the Underworld3 dependency used to test a specific benchmark commit.

## Benchmark notebook style

- Follow the [Kramer annulus notebook script](https://github.com/gthyagi/UW3_Annulus_Spherical_Benchmarks/blob/main/benchmarks/annulus/ex_stokes_kramer.py) for Jupytext Percent formatting. Start Markdown cells with `# %% [markdown]`, use `# ##` for the benchmark title and `# ###` for stage headings, and start code cells with `# %%`. Keep explanatory text in the Markdown cells as Python comments. Omit generated Jupytext headers. Preserve the model code, the order of scientific steps, and any execution tags when converting existing cells.

  ```python
  # %% [markdown]
  # ### Create Mesh

  # %%
  # Mesh construction goes here.
  ```

- Keep separate, runnable cells for editable inputs, mesh and fields, material and solver setup, solving or advancing the model, comparing with the reference, and inspecting results. Expose the objects created in each stage so readers can inspect them and rerun the next stage. Use end-to-end solver functions for command-line and test orchestration.
- Reserve `model_inputs/` for datasets consumed by the model. Set run parameters such as mesh resolution in the notebook's editable input cell. Add a short README in `model_inputs/` when the case needs no external dataset.
- Keep the numerical operations for each stage next to its Markdown explanation. When a stage needs a helper, use that same helper in the notebook, CLI, and pytest. Keep command-line orchestration at the end of the file and exclude it from notebook execution.
- Open the edited script as a Jupytext notebook and verify its runnable cells with an Underworld3 kernel. Check the corresponding command-line or pytest entry point for the case being edited.
