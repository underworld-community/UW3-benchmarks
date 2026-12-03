## Summary

Describe the change and how you verified it.

## New benchmark checklist

Complete this section when adding a benchmark directory.

- [ ] I used `benchmarks/<benchmark_name>/`, with underscores between words in directory and Python file names, and added the case to the benchmark catalog linked from the README.
- [ ] The case README explains what Underworld3 reproduces, cites the original publication or reference solution, and documents the inputs and commands to run, test, and plot the case.
- [ ] I documented the numerical metrics, reference values, units, and reasons for the test tolerances. Any files in `model_inputs/` are datasets with a documented source.
- [ ] I checked the case layout with `python3 .github/scripts/check_benchmark_submission.py --base main --structure-only` or reviewed the equivalent submission summary.
- [ ] `tests/serial/` includes a `test_NNNN_description.py` numerical check that passes on Stable Underworld3. I listed the version, commands, and results in this PR.
- [ ] `tests/parallel/` includes a `ptest_NNNN_description.py` check for the documented MPI configuration, or a README explaining parallel coverage. I reported the MPI results if applicable.
- [ ] I tracked only `output/README.md` in `output/` and kept generated results, including `.h5` and `.hdf5` files, local.

[Benchmark guidelines](https://github.com/gthyagi/UW3-benchmarks/blob/main/docs/developer/guides/benchmark-guidelines.md)
