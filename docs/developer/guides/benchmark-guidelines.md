# Benchmark guidelines

A benchmark tests a specific numerical claim. Give each case a stable name and a directory under `benchmarks/<benchmark_name>/`. Use the [Darcy flow demo](../../../benchmarks/demo/README.md) as a worked example. Keep variants of one problem with that case and identify them by their published names or case IDs.

## What to include

- **Case README.** Explain the problem and which part Underworld3 reproduces. Cite the original publication or analytical solution and relevant follow-up work. Describe departures from the reference setup and their likely effect on the comparison.
- **Model and inputs.** Document governing equations, domain geometry, material laws and units, initial and boundary conditions, mesh resolution, solver options, and stopping criteria. Include any small input files the model needs and document their source.
- **Metrics and references.** For each quantity, record its units, where and when it is measured, how it is computed, the reference value, and a justified tolerance. State how a cross-code result was obtained and identify the other code's version and case parameters.
- **Run and plot commands.** Give commands for the fast check and full run, and describe expected outputs. Save computed values to a small machine-readable file and have the plot read that file. Use the [plotting guide](uw-line-diagrams.md) for figure conventions.
- **Numerical tests.** Run the same model as the documented workflow in at least one named, headless pytest with a meaningful numerical assertion. Keep test outputs in a temporary directory. A failure should show the measured value, expected value, and tolerance.

For a mesh refinement study, report the metric and error at each mesh size and compare the trend with the expected order when it is known. Include the full study separately from the fast test. ASPECT's Blankenbach case illustrates how reference data, diagnostics, and convergence plots fit together. [ASPECT Blankenbach benchmark](https://aspect-documentation.readthedocs.io/en/v3.1.0/user/benchmarks/benchmarks/blankenbach/README.html)

## Record references and refinement results

Record the publication, table, figure, or analytical expression that defines
each reference. For a data file, give its source, units, and any conversion or
digitization steps. Keep datasets consumed by the model in `model_inputs/`.
For an analytical reference, record the equation or implementation and the
parameters used to compute it.

Use these columns when reporting a mesh-refinement study. Put the benchmark
and Underworld3 revisions, solver options, and MPI rank count next to the table.

| Resolution or cell size | Measured value and units | Reference value | Error | Tolerance |
| --- | --- | --- | --- | --- |
| | | | | |

Include the command that regenerates the figure and identify the output file
it reads. Keep pending runs and missing references explicit in the case README.

## Naming and pytest

Use underscores between words in new benchmark directory names and Python filenames, for example `darcy_1d/model_inputs/`. Keep existing launcher paths when reorganizing a case.

Use `test_NNNN_description.py` for serial tests and `ptest_NNNN_description.py` for opt-in parallel checks. Reuse the upstream topic number when the case corresponds to an Underworld3 test. Mark integration and regression checks `level_2` and solver and physics checks `level_3` as appropriate. Use pytest fixtures for temporary output and setup. Routine collection finds `test_*.py`; pass the `ptest_*.py` path explicitly for a comparison that launches its own MPI ranks. [Underworld3 testing conventions](https://github.com/underworldcode/underworld3/blob/v3.2.0/docs/developer/UW3_Style_and_Patterns_Guide.md#test-files)

## Review and report results

1. Check the published setup before changing model assumptions. Verify that the numerical measurement matches its definition in the reference. For example, the ASPECT sinking-block reference reports the vertical speed at the block center after one step. [ASPECT sinking-block benchmark](https://aspect-documentation.readthedocs.io/en/v2.5.0/user/benchmarks/benchmarks/sinking_block/doc/sinking_block.html)
2. Run the fast test with the pinned Underworld3 release and regenerate the comparison figure. If the case claims MPI support, compare the documented parallel configuration with serial results.
3. Record the benchmark commit, Underworld3 revision, commands, resolution, rank count, observed errors, and remaining checks. Explain changes to a reference value or tolerance with scientific evidence.
4. Update the [benchmark catalog](../../benchmark_catalog.md). Use experimental status for cases with unresolved scientific questions or without an agreed reference.

## Continuous integration

- **Stable** tests pull requests using the pinned Underworld3 release. Default-branch runs also provide the published case results. Require the Stable result for merges where branch protection has been configured.
- **Development** is a scheduled or manual compatibility check against upstream Underworld3 `development`. Keep its failures visible while allowing Stable-checked contributions to merge. When offering a manual custom-revision run, resolve the supplied Underworld3 revision to an exact commit.
- Use GitHub-hosted runners, the `pull_request` event for contributor code, read-only repository access, and no repository secrets. Honor fork approval settings. Keep execution of contributor code out of `pull_request_target` workflows. Apply the same credential limits to Development and custom revisions. Pin third-party actions to full commit SHAs. [GitHub Actions security guidance](https://docs.github.com/en/actions/reference/security/secure-use)
- Set job timeouts and cancel redundant runs. Keep expense predictable by running fast cases in routine CI and leaving full-resolution and MPI checks separate. Respect the host repository's Actions settings and usage limits. [GitHub Actions terms](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features)
- Report case outcomes and exact benchmark and Underworld3 revisions. Distinguish skipped cases and environment setup errors from numerical failures. Publish pytest reports and logs. Track fork PR verification separately.
- Label each badge with the serial suite or individual case it covers. Link to the relevant workflow's default-branch results. Keep custom-revision results in the manual run summary. [GitHub Actions badges](https://docs.github.com/en/actions/how-tos/monitor-workflows/add-a-status-badge)
