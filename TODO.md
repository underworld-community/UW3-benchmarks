# Underworld3 Benchmarks — TODO

**Aim.** Update the existing benchmarks for the current stable Underworld3 release and make them easy to find, run, reproduce, and validate. Use **v3.2.0** as the initial migration target and track compatibility with upstream `development`. [Underworld3 v3.2.0 release](https://github.com/underworldcode/underworld3/releases/tag/v3.2.0)

## Proposed repository structure

```text
UW3-benchmarks/
├── README.md
├── TODO.md
├── AGENTS.md
├── demo/
│   ├── README.md
│   ├── benchmark_scripts/
│   ├── tests/
│   ├── postprocessing/
│   ├── model_inputs/
│   └── output/                   # Local figures and reports
├── benchmarks/
│   ├── darcy_1d/
│   ├── solcx/
│   ├── sinking-block/
│   ├── blankenbach-convection/
│   ├── bunge-annulus-convection/
│   └── …                         # One directory per named benchmark
├── docs/
│   ├── advanced/
│   │   └── running-benchmarks.md
│   └── developer/
│       ├── index.md
│       └── guides/
│           ├── benchmark-guidelines.md
│           └── uw-line-diagrams.md
└── .github/
    └── workflows/
```

**Progress.** All 19 legacy entry points have named case homes. Eighteen scripts route to v3.2.0 models with documented numerical checks, including variants that share a case. The thrust wedge is archived with a guarded output directory. Its yield law and reference keep it experimental. See the catalog for the difference between a passing verification variant and a published comparison.

The local v3.2.0 suite, the [full Stable suite](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46820421258), and the [full Development suite](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46820425510) each passed 24 checks and skipped the archived thrust wedge. Darcy and SolCx also passed both GitHub Actions pilots. The migrated suite uses one environment setup for all pull-request checks. The three dedicated Darcy and SolCx one-versus-two-rank checks passed locally and on [GitHub-hosted Linux](https://github.com/gthyagi/UW3-benchmarks/actions/runs/46826305356). They run separately from routine CI. Fork approval behavior and publication of per-case badges remain pending. The direct equal-viscosity sinking-block comparison passed at 32 and 64 cells per side. Underworld3 and ASPECT center velocities agreed within 0.003%.

## 1. Inventory, organize, and migrate

- [x] **Audit all 19 scripts**, including work in progress. Record the physics, geometry, published case or analytical reference, dependencies, measured quantities, and existing validation checks.
- [x] **Place each case directly under `benchmarks/<benchmark_name>/`.** Use recognizable names and keep variants together under their published case IDs. Record experimental status in the catalog and case README. Map old paths to new ones and update links and commands as cases move.
- [ ] **Pin and verify the Underworld3 environment.** Verify the setup from a clean installation, migrate obsolete APIs, and record separately whether each case runs and whether it reproduces the reference result.
- [x] **Use the sinking-block case for the first ASPECT comparison.** Check geometry, material properties, boundary conditions, and measurement before comparing vertical speed at the block center after one step. Document any differences. [ASPECT sinking-block benchmark](https://aspect-documentation.readthedocs.io/en/v2.5.0/user/benchmarks/benchmarks/sinking_block/doc/sinking_block.html)

## 2. Build the starter benchmark in `demo/`

- [x] **Use 1D Darcy flow as the worked example.** Reuse the benchmark’s numerical setup so the demo and catalog entry stay in sync. Include the files needed to run the model, regenerate its comparison figure, and run pytest.
- [x] **Write `demo/README.md`.** Explain exactly what is benchmarked in Underworld3. Identify the published case or analytical solution, cite its source and relevant follow-up publications, and document assumptions specific to this implementation.
- [x] **Show the complete workflow.** Document how to install, run, plot, and test the demo. Show the expected result and explain the pass tolerance. Walk through adapting the example and setting up tests, GitHub Actions, and badges in a contributor’s own repository.

## 3. Improve navigation and contributor guides

- [x] **Rewrite the root `README.md`** around Underworld3’s **Getting Started**, **Advanced Usage**, and **Developer Documentation**. Link to official installation instructions and the demo. Provide a catalog grouped by physics, with geometry, reference, and validation status for each case. [Underworld3 documentation](https://underworld3.readthedocs.io/en/latest/)
- [x] **Write `docs/advanced/running-benchmarks.md`.** Explain full-resolution runs, mesh refinement, and MPI. Keep case-specific commands in each case README.
- [x] **Write `docs/developer/guides/benchmark-guidelines.md`.** Define what every case must document, including governing equations, geometry, material laws, initial and boundary conditions, resolution, and reference results. For each metric, specify units, where and when it is measured, and a justified tolerance. Include submission and review instructions. Add `CONTRIBUTING.md` if broader guidance is needed.
- [ ] **Keep model inputs, reference data, plotting code, and tests with each case.** Generate figures from machine-readable results and record the source of every reference value. Include error versus mesh size where refinement helps establish accuracy. [ASPECT Blankenbach benchmark](https://aspect-documentation.readthedocs.io/en/v3.1.0/user/benchmarks/benchmarks/blankenbach/README.html)
- [ ] **Copy the upstream figure guide** to `docs/developer/guides/uw-line-diagrams.md` after confirming the license covers that file. Preserve attribution, record the upstream revision, verify links and assets, and link to it from the benchmark guidelines. [Underworld3 figure guide](https://github.com/underworldcode/underworld3/blob/development/docs/developer/guides/uw-line-diagrams.md)

## 4. Test every benchmark and display compatibility results

- [ ] **Give every benchmark a named pytest check.** Run it without a display and assert a meaningful numerical result. On failure, report the measured value, reference value, and tolerance. Keep full-resolution, refinement, and MPI runs separately runnable. [ASPECT testing guide](https://aspect-documentation.readthedocs.io/en/latest/user/extending/testing/running-tests.html)
- [x] **Stable.** Run fast checks on the benchmark code submitted in each pull request using the pinned Underworld3 release. Make this a required merge check where branch protection is configured. Run the same checks on the benchmark repository’s default branch to refresh published results.
- [x] **Development.** Run the same checks against upstream Underworld3 `development` on a modest schedule using the benchmark repository’s default branch. Allow manual runs from a selected benchmark branch. Use failures to flag upcoming compatibility issues without blocking merges.
- [x] **Custom Underworld3 revision.** Allow an optional manual run against a user-specified Underworld3 branch or commit. Resolve it to an exact commit and show the result in the run summary. This supports contributors developing a benchmark and a related Underworld3 change in parallel.
- [x] **Limit workflow permissions.** Use `pull_request` on GitHub-hosted runners for contributor tests, with read-only repository access and no repository secrets. Honor fork approval settings. Do not use `pull_request_target` to execute contributor code. Pin third-party actions to full commit SHAs. Run Development and custom Underworld3 revisions with the same limits on credentials and repository access. [GitHub Actions security guidance](https://docs.github.com/en/actions/reference/security/secure-use)
- [x] **Keep routine CI within GitHub Actions limits.** Set job timeouts and avoid duplicate runs. Keep resource-intensive validation out of the routine pull-request workflow. Check the host repository’s Actions settings and applicable runner, compute, and artifact limits before enabling the workflows. [GitHub Actions terms](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features) · [Workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
- [x] **Report which code was tested and what happened.** Record the exact benchmark commit and Underworld3 commit or release. Report pass, fail, or skip with a reason for each case. Distinguish environment setup errors from numerical failures and publish pytest reports and logs. [GitHub’s Python testing guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [ ] **Verify the workflows before publishing badges.** Test a pull request from a fork and confirm that permissions, approval behavior, and pytest reporting match the design. Pilot **Stable** and **Development** badges in `demo/README.md`, then add them to each case README. Each badge should reflect that case’s latest completed check on the benchmark repository’s default branch and link to the run summary. Label which checks it covers. [GitHub Actions status badges](https://docs.github.com/en/actions/how-tos/monitor-workflows/add-a-status-badge)

## 5. Add repository-wide agent instructions

- [x] **Write a concise `AGENTS.md`.** Point agents to the relevant guides, tell them to check existing work and verify the active Underworld3 environment, and give commands to test one case or the full fast suite. [Underworld3 agent instructions](https://github.com/underworldcode/underworld3/blob/development/CLAUDE.md) · [ASPECT agent instructions](https://github.com/geodynamics/aspect/blob/main/AGENTS.md)
- [x] **Require numerical pytest coverage for every benchmark.** Agents must add or update checks for each case they change, justify changes to model assumptions, reference values, or tolerances, and report the exact Underworld3 revision, commands run, results, and checks still pending.
