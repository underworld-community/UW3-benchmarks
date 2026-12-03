# Underworld3 Benchmarks — TODO

**Aim.** Make Underworld3 benchmarks easy to find, run, reproduce, and validate. Use Stable for routine testing and upstream `development` to check compatibility with upcoming changes.

## Repository structure

```text
UW3-benchmarks/
├── README.md
├── CONTRIBUTING.md
├── TODO.md
├── AGENTS.md
├── benchmarks/
│   ├── demo/
│   │   ├── README.md
│   │   ├── benchmark_scripts/
│   │   ├── tests/
│   │   │   ├── serial/
│   │   │   └── parallel/
│   │   ├── postprocessing/
│   │   ├── model_inputs/
│   │   └── output/                   # Local figures and reports
│   ├── darcy_1d/
│   ├── solcx/
│   ├── sinking_block/
│   ├── blankenbach_convection/
│   ├── bunge_annulus_convection/
│   └── …                         # One directory per named benchmark
├── docs/
│   ├── benchmark_catalog.md
│   ├── advanced/
│   │   └── running-benchmarks.md
│   └── developer/
│       ├── index.md
│       └── guides/
│           ├── benchmark-guidelines.md
│           └── uw-line-diagrams.md
└── .github/
    ├── pull_request_template.md
    ├── scripts/
    └── workflows/
```

All 17 benchmark cases and the demo use the standard folder layout. The 19 original `Working/` and `WIP/` entry points remain available. The [benchmark catalog](docs/benchmark_catalog.md) records verified and pending comparisons.

## Current implementation status

- [x] **Provide a structure-only submission check.** Report missing folders, files, test names, and committed outputs without starting a benchmark or pytest.
- [x] **Document reference and refinement reporting.** The benchmark guidelines specify provenance, units, error metrics, and the information needed to regenerate a figure.
- [x] **Restore paths for the ASPECT helper and King launchers.** The ASPECT workflow points to its existing comparison helper. The King launchers point to the restored TALA and EBA notebook scripts.
- [ ] **Reconnect the remaining serial tests.** The [catalog](docs/benchmark_catalog.md#current-test-status) lists the cases whose test entry points need contributor updates.
- [ ] **Reconcile the full draft with upstream.** The draft PR has overlapping paths with upstream `main`.

## Verified results from earlier commits

The full suites at benchmark commit `cb17a9b4e93ea50d0892547cc71e3627ba19a673` each reported **24 passed, 0 failed, 1 skipped**. The thrust-wedge check skipped because its legacy yield law and quantitative reference are unresolved.

| Target | Underworld3 revision | GitHub Actions |
| --- | --- | --- |
| Stable | `v3.2.0` (`561e3829398744a77f6b6c3a78f25437f88eba80`) | [Stable suite](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46833910379) |
| Development | `aace8b544c039be2ccad7f1388dd13d981501b51` | [Development suite](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46833910602) |

At those same revisions, all four opt-in MPI checks passed locally on both targets, covering Darcy, SolCx, and the demo. After the wrapper cleanup, Darcy's targeted Stable checks passed at `b4e2959`, and SolCx's serial and MPI checks passed on both targets at `f4e7a59`. Darcy and SolCx also passed the earlier [GitHub-hosted MPI checks](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46826305356).

The equal-viscosity sinking-block comparison passed at 32 and 64 cells per side. Underworld3 and ASPECT center velocities agreed within 0.003%. [Sinking-block comparison run](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46820629717)

## 1. Inventory, organize, and migrate

- [x] **Audit all 19 scripts**, including work in progress. Record the physics, geometry, published case or analytical reference, dependencies, measured quantities, and existing validation checks.
- [x] **Place each case directly under `benchmarks/<benchmark_name>/`.** Use recognizable names and keep variants together under their published case IDs. Record experimental status in the catalog and case README. Map old paths to new ones and update links and commands as cases move.
- [x] **Pin and verify the Stable CI environment.** The full suite ran on a clean GitHub-hosted environment. CI checks the release tag against the reviewed commit.
- [ ] **Finish the pending scientific comparisons.** Resolve the thrust-wedge yield law and reference, and reproduce the outstanding published results listed in the catalog.
- [x] **Use the sinking-block case for the first ASPECT comparison.** Check geometry, material properties, boundary conditions, and measurement before comparing vertical speed at the block center after one step. Document any differences. [ASPECT sinking-block benchmark](https://aspect-documentation.readthedocs.io/en/v2.5.0/user/benchmarks/benchmarks/sinking_block/doc/sinking_block.html)

## 2. Build the starter benchmark in `benchmarks/demo/`

- [x] **Use 1D Darcy flow as the worked example.** Include an independent solver, inputs, plotter, and tests so contributors can run a copy without another benchmark directory.
- [x] **Write `benchmarks/demo/README.md`.** Explain exactly what is benchmarked in Underworld3. Identify the published case or analytical solution, cite its source and relevant follow-up publications, and document assumptions specific to this implementation.
- [x] **Document the demo workflow.** Link to upstream installation guides for Stable and Development. Document how to run, plot, and test the demo, and point readers to the case reference and tolerances.
- [x] **Document how to contribute a case.** Explain how to fork the repository, get the demo from Git or a ZIP, copy editable inputs, run local tests, and open a pull request. [Contribution guide](CONTRIBUTING.md)

## 3. Improve navigation and contributor guides

- [x] **Update the root README and catalog.** Link to Stable and Development installation options, the demo, test results, and the contribution guide. Keep the case list on its own page with physics, geometry, reference, and validation status. [README](README.md) · [Benchmark catalog](docs/benchmark_catalog.md)
- [x] **Write `docs/advanced/running-benchmarks.md`.** Explain full-resolution runs, mesh refinement, and MPI. Keep case-specific commands in each case README.
- [x] **Write `docs/developer/guides/benchmark-guidelines.md`.** Define what each case must document, including its equations, model setup, reference results, and numerical tolerances. Include submission and review instructions.
- [x] **Standardize the demo, Darcy, and SolCx folders.** Use underscore names and Underworld3-style pytest names, and keep generated output local.
- [x] **Apply the standard layout to the remaining cases.** Use underscore names and separate benchmark scripts, model inputs, postprocessing, serial tests, parallel coverage, and local output. Preserve Jupytext cells and the original launchers as cases move.
- [ ] **Document additional reference data and refinement results.** Generate figures from numerical results, record the source of each reference value, and include error versus mesh size where refinement helps establish accuracy. [ASPECT Blankenbach benchmark](https://aspect-documentation.readthedocs.io/en/v3.1.0/user/benchmarks/benchmarks/blankenbach/README.html)
- [ ] **Copy the upstream figure guide** to `docs/developer/guides/uw-line-diagrams.md` after confirming the license covers that file. Preserve attribution, record the upstream revision, verify links and assets, and link to it from the benchmark guidelines. [Underworld3 figure guide](https://github.com/underworldcode/underworld3/blob/development/docs/developer/guides/uw-line-diagrams.md)

## 4. Test every benchmark and display compatibility results

- [x] **Add named serial pytest files.** Each case has a check file. See the current implementation status for restored scripts whose test entry points still need updating. Keep full-resolution, refinement, and MPI runs separately runnable.
- [ ] **Complete quantitative test coverage.** Replace the thrust-wedge skip once the reference is established. Extend verification tests to cover outstanding published comparisons. Include the measured value, reference value, and tolerance in numerical failure messages. [ASPECT testing guide](https://aspect-documentation.readthedocs.io/en/latest/user/extending/testing/running-tests.html)
- [x] **Stable for routine checks.** Use the latest stable release for routine local work. Stable CI runs the fast suite on pull requests, relevant default-branch pushes, and on demand using a pinned Underworld3 release and commit. To reproduce a CI result locally, use the revision recorded in that run.
- [x] **Development for compatibility.** Run the same fast suite on upstream `development` weekly and on demand. Record the resolved commit for each run. Use failures to flag upcoming compatibility issues while keeping them advisory for merges.
- [x] **Check new benchmark submissions.** The PR template lists what contributors must include. The **Benchmark submission** job reports missing files, layout violations, and test results together. Each new case needs a passing Stable serial test. Any supplied MPI tests also run. [PR template](.github/pull_request_template.md)
- [x] **Custom Underworld3 revision.** Allow an optional manual run against a user-specified Underworld3 branch or commit. Resolve it to an exact commit and show the result in the run summary. This supports contributors developing a benchmark and a related Underworld3 change in parallel.
- [x] **Limit workflow permissions.** Use `pull_request` on GitHub-hosted runners for contributor tests, with read-only repository access and no repository secrets. Honor fork approval settings. Do not use `pull_request_target` to execute contributor code. Pin third-party actions to full commit SHAs. Run Development and custom Underworld3 revisions with the same limits on credentials and repository access. [GitHub Actions security guidance](https://docs.github.com/en/actions/reference/security/secure-use)
- [x] **Keep routine CI within GitHub Actions limits.** Set job timeouts and avoid duplicate runs. Keep resource-intensive validation out of the routine pull-request workflow. Check the host repository’s Actions settings and applicable runner, compute, and artifact limits before enabling the workflows. [GitHub Actions terms](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features) · [Workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
- [x] **Report which code was tested and what happened.** Record the exact benchmark and Underworld3 commit SHAs, plus the Underworld3 release tag when applicable. Report commands, passes, failures, and skips with reasons. Distinguish environment setup errors from numerical failures and publish pytest reports and logs. [GitHub’s Python testing guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [ ] **Verify a pull request from a fork.** Confirm permissions, contributor approval behavior, and the Stable suite and Benchmark submission summaries. Verify that contributors see missing-file and missing-test errors together. Require Stable checks where branch protection is configured.
- [x] **Publish live Stable and Development badges.** Show the full serial suite in the root README and dedicated serial checks in the demo, Darcy 1D, and SolCx READMEs. Link badges to the default-branch workflow runs and use the suite summaries for all other case results. [GitHub Actions status badges](https://docs.github.com/en/actions/how-tos/monitor-workflows/add-a-status-badge)

## 5. Add repository-wide agent instructions

- [x] **Write a concise `AGENTS.md`.** Use Stable for routine checks and Development for compatibility. Point agents to the relevant guides, require environment and revision verification, and give commands to test one case or the full fast suite. [Underworld3 agent instructions](https://github.com/underworldcode/underworld3/blob/development/CLAUDE.md) · [ASPECT agent instructions](https://github.com/geodynamics/aspect/blob/main/AGENTS.md)
- [x] **Require numerical pytest coverage for every benchmark.** Agents must add or update checks for each case they change, justify changes to model assumptions, reference values, or tolerances, and report the exact Underworld3 revision, commands run, results, and checks still pending.
