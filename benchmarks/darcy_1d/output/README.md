# Local benchmark output

The benchmark runner creates `figures/` for comparison plots. Use `reports/`
for local reports and PDFs. Git ignores everything here except this README.

Keep raw model output and checkpoints, including `.h5` and `.hdf5` files,
on local storage. Do not commit them or upload them as GitHub Actions artifacts.
Underworld3 may cache meshes in the ignored `.meshes/` directory.
