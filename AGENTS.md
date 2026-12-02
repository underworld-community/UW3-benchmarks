# Agent instructions for Underworld3 benchmarks

Read [the benchmark guidelines](docs/developer/guides/benchmark-guidelines.md) before editing a case. Read the case README, the relevant source publication, and the [TODO](TODO.md). Inspect the working tree and overlapping work before editing. Keep changes scoped to the case and preserve unrelated edits.

- Use the latest stable Underworld3 release for routine local checks and upstream `development` for compatibility checks. To reproduce a CI result, use the revision recorded in that run. Verify the imported package version and path before testing. Inspect the API at the tested revision for solver changes.
- Keep migrated cases in `benchmarks/<benchmark_name>/` with their README, inputs, reference values, plot commands, and tests. Keep tutorial steps in `demo/` and shared guidance in `docs/`.
- Preserve the scientific setup. Document the reason and evidence for changes to equations, material laws, initial and boundary conditions, measured quantities, reference values, or tolerances. A solver migration alone does not justify those changes.
- Add or update a named numerical pytest for every benchmark you touch. Exercise the same model used in the documented run. Use an independent analytical or published reference and a justified tolerance. Keep the fast check headless and exercise expensive refinement or MPI runs separately.
- From the benchmark root in the active Underworld3 environment, run a single case with `python -m pytest -q benchmarks/darcy_1d` or the fast suite with `python -m pytest -q benchmarks demo`. Report the exact Underworld3 commit SHA, the release tag when applicable, the commands, the results, and any checks still pending.
- Use [the plotting guide](docs/developer/guides/uw-line-diagrams.md) for figures. Read the numerical output when plotting and keep generated results out of version control unless they are intentional reference data.
- For CI changes, follow [the workflow safeguards](docs/developer/guides/benchmark-guidelines.md#continuous-integration). Stable and Development refer to the Underworld3 dependency used to test a specific benchmark commit.
